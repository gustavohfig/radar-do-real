"""Batch news classification: cache -> batches -> provider (retry/backoff, budget) -> validation.

Flow for a list of NewsItem:
1. Same normalized text is classified once per run (several news_ids may share it).
2. Cache lookup by sha256(text | model | prompt_version | prompt_sha) for the PRIMARY provider: a text
   it labeled before is never sent again. A fallback's cached label (e.g. Ollama while Gemini had no quota) is
   reused only when the chain falls back to that provider again; otherwise the primary relabels the text.
3. Remaining texts go in batches (short ids n1..nK in the prompt). The answer must hold exactly
   the ids sent: invalid / missing ids are re-sent alone (up to `max_resend_rounds`), extra or
   duplicated ids are dropped.
4. Each request passes the daily budget check and the local RPM limiter; 429 (per minute),
   5xx and network errors are retried with exponential backoff (server retryDelay wins).
   An empty answer is retried once. Daily quota, budget, persistent failure or an unavailable
   provider switch to the next provider (Gemini -> Ollama); with no provider left the run stops
   cleanly. After a daily-quota 429 the provider is skipped for the rest of the Pacific day.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import ValidationError

from enrichment.cache import CallRecord, LabelCache, make_cache_key, text_hash
from enrichment.providers import (
    EmptyResponse,
    FatalError,
    LLMProvider,
    ProviderError,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    TransientError,
)
from enrichment.ratelimit import RateLimiter, backoff_delay
from enrichment.schema import OPTIONAL_FIELDS, LabelOut, NewsClassification, NewsItem, batch_json_schema
from enrichment.store import StoredLabel

logger = logging.getLogger("enrichment.classifier")

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_THOUSANDS_RE = re.compile(r"\d{1,3}([.,])\d{3}(?:\1\d{3})*")
MAX_EMPTY_ANSWERS = 2  # an empty answer is retried once, then the provider counts as failed


class BudgetExhausted(QuotaExhausted):
    """Local daily request budget reached."""

    kind = "budget_exhausted"


class ProviderFailed(ProviderError):
    """Retries exhausted on transient errors."""

    kind = "failed"


@dataclass
class ProviderSlot:
    """A provider plus its local limits."""

    provider: LLMProvider
    limiter: RateLimiter
    daily_budget: int


@dataclass
class RunStats:
    items: int = 0
    unique_texts: int = 0
    cache_hits: int = 0          # unique texts answered by the cache
    classified: int = 0          # unique texts answered by the LLM in this run
    failed: int = 0              # unique texts left without a label
    calls: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    resent_ids: int = 0
    extra_ids: int = 0
    stopped_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _number_forms(token: str) -> set[str]:
    """Readings of a number token: decimal comma = point (5,22 == 5.22) and, when the separators group digits in
    threes, also the integer without them ("5.000" == "5,000" == "5000")."""
    forms = {token.replace(",", ".")}
    if _THOUSANDS_RE.fullmatch(token):
        forms.add(token.replace(".", "").replace(",", ""))
    return forms


def numbers_grounded(rationale: str, item: NewsItem) -> bool:
    """True if every number cited in the rationale also appears in the article text."""
    source = f"{item.title} {item.description or ''}"
    found: set[str] = set().union(*(_number_forms(n) for n in _NUM_RE.findall(source)))
    return all(_number_forms(n) & found for n in _NUM_RE.findall(rationale))


def load_prompt(path: Any) -> tuple[str, str]:
    """(template, sha256[:12]) of a prompt file; the template must contain {news_json}."""
    template = path.read_text(encoding="utf-8")
    if "{news_json}" not in template:
        raise ValueError(f"prompt {path} has no {{news_json}} placeholder")
    return template, hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def build_prompt(template: str, batch: list[tuple[str, NewsItem]]) -> str:
    """Fill the template with the batch as a JSON list of {id, date?, title, description?}."""
    payload = []
    for short_id, item in batch:
        rec: dict[str, Any] = {"id": short_id}
        if item.published_at_utc:
            rec["date"] = item.published_at_utc.date().isoformat()
        rec["title"] = item.title
        if item.description:
            rec["description"] = item.description
        payload.append(rec)
    return template.replace("{news_json}", json.dumps(payload, ensure_ascii=False, indent=0))


def parse_batch_answer(text: str, sent_ids: list[str]) -> tuple[dict[str, NewsClassification], list[str], int]:
    """Validate a batch answer against the ids sent.

    Returns (valid labels by id, ids to re-send, number of extra/duplicated ids dropped).
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Answer is not valid JSON (%d chars); re-sending the whole batch", len(text))
        return {}, list(sent_ids), 0
    rows = data.get("labels") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        logger.warning("Answer has no 'labels' list; re-sending the whole batch")
        return {}, list(sent_ids), 0
    expected = set(sent_ids)
    seen: dict[str, int] = {}
    valid: dict[str, NewsClassification] = {}
    extra = 0
    for row in rows:
        rid = row.get("id") if isinstance(row, dict) else None
        rid = str(rid).strip() if rid is not None else None
        if rid not in expected:
            extra += 1
            continue
        seen[rid] = seen.get(rid, 0) + 1
        try:
            valid[rid] = NewsClassification.model_validate(LabelOut.model_validate(row).model_dump(exclude={"id"}))
        except ValidationError as exc:
            logger.warning("Invalid label for %s: %s", rid, exc.errors()[0].get("msg"))
    dup = {rid for rid, n in seen.items() if n > 1}
    for rid in dup:  # conflicting answers for one id: trust none of them
        valid.pop(rid, None)
    extra += sum(seen[r] - 1 for r in dup)
    missing = [rid for rid in sent_ids if rid not in valid]
    return valid, missing, extra


class NewsClassifier:
    """Classify articles with a provider chain, a cache and local limits."""

    def __init__(self, slots: list[ProviderSlot], cache: LabelCache, template: str, prompt_sha: str,
                 prompt_version: str, batch_size: int = 25, max_attempts: int = 5,
                 max_resend_rounds: int = 2, backoff_base_s: float = 2.0, backoff_max_s: float = 90.0,
                 sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        if not slots:
            raise ValueError("at least one provider is required")
        self.slots = slots
        self.cache = cache
        self.template = template
        self.prompt_sha = prompt_sha
        self.prompt_version = prompt_version
        self.batch_size = max(1, batch_size)
        self.max_attempts = max(1, max_attempts)
        self.max_resend_rounds = max(0, max_resend_rounds)
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._sleep = sleep
        self._rng = rng
        self._now = now
        self._slot_idx = 0
        self.stats = RunStats()
        # optional answer fields (e.g. is_market_recap in classify_v2) are asked only if the prompt mentions them
        self.schema = batch_json_schema(tuple(f for f in OPTIONAL_FIELDS if f in template))

    # ------------------------------------------------------------------ keys / cache
    def _key(self, t_hash: str, model: str) -> str:
        return make_cache_key(t_hash, model, self.prompt_version, self.prompt_sha)

    def cached_labels(self, hashes: list[str], slots: list[ProviderSlot] | None = None
                      ) -> dict[str, tuple[NewsClassification, LLMProvider]]:
        """Cached labels by text hash, looking at the models of `slots` (default: every provider) in chain order."""
        found: dict[str, tuple[NewsClassification, LLMProvider]] = {}
        for slot in self.slots if slots is None else slots:
            todo = [h for h in hashes if h not in found]
            if not todo:
                break
            keys = {self._key(h, slot.provider.model): h for h in todo}
            for key, label in self.cache.get_many(list(keys)).items():
                found[keys[key]] = (label, slot.provider)
        return found

    # ------------------------------------------------------------------ provider calls
    def _current(self) -> ProviderSlot | None:
        return self.slots[self._slot_idx] if self._slot_idx < len(self.slots) else None

    def _advance(self, reason: ProviderError) -> ProviderSlot | None:
        """Switch to the next provider after `reason`; None when the chain is exhausted."""
        slot = self._current()
        name = slot.provider.name if slot else "?"
        self._slot_idx += 1
        nxt = self._current()
        if nxt is None:
            self.stats.stopped_reason = f"{name}: {reason.kind}: {reason}"
            logger.warning("Provider %s stopped (%s: %s); no fallback left", name, reason.kind, reason)
        else:
            logger.warning("Provider %s stopped (%s: %s); falling back to %s",
                           name, reason.kind, reason, nxt.provider.name)
        return nxt

    def _call(self, slot: ProviderSlot, prompt: str, n_items: int) -> str:
        """One logical request with budget, rate limit and retries; returns the raw JSON text."""
        p = slot.provider
        p.check_available()
        if self.cache.quota_exhausted_today(p.name, self._now()):
            raise QuotaExhausted("daily quota already exhausted earlier today (Pacific day); not calling again")
        empties = 0
        for attempt in range(1, self.max_attempts + 1):
            used = self.cache.calls_today(p.name, self._now())
            if used >= slot.daily_budget:
                raise BudgetExhausted(f"daily budget of {slot.daily_budget} requests reached ({used} used)")
            slot.limiter.acquire()
            t0 = time.monotonic()
            try:
                resp = p.generate_json(prompt, self.schema)
            except (RateLimited, TransientError) as exc:
                self._log(p, n_items, None, time.monotonic() - t0, f"error:{exc.kind}")
                empties += isinstance(exc, EmptyResponse)
                if empties >= MAX_EMPTY_ANSWERS:
                    raise ProviderFailed(f"{empties} empty answers") from None
                if attempt == self.max_attempts:
                    raise ProviderFailed(f"{self.max_attempts} attempts failed, last: {exc}") from None
                retry_after = getattr(exc, "retry_after_s", None)
                delay = backoff_delay(attempt, self.backoff_base_s, self.backoff_max_s, retry_after, self._rng)
                logger.warning("%s %s (attempt %d/%d); retrying in %.1fs",
                               p.name, exc.kind, attempt, self.max_attempts, delay)
                self._sleep(delay)
                continue
            except ProviderError as exc:
                self._log(p, n_items, None, time.monotonic() - t0, f"error:{exc.kind}")
                raise
            self._log(p, n_items, resp, time.monotonic() - t0, "ok")
            return resp.text
        raise AssertionError("unreachable")

    def _log(self, p: LLMProvider, n_items: int, resp: Any, latency: float, status: str) -> None:
        pt = getattr(resp, "prompt_tokens", None)
        ot = getattr(resp, "output_tokens", None)
        tt = getattr(resp, "total_tokens", None)
        self.cache.log_call(CallRecord(p.name, p.model, self.prompt_version, n_items, pt, ot, tt, latency, status),
                            self._now())
        self.stats.calls[p.name] = self.stats.calls.get(p.name, 0) + 1
        self.stats.prompt_tokens += pt or 0
        self.stats.output_tokens += ot or 0
        self.stats.total_tokens += tt or 0
        logger.info("LLM call provider=%s model=%s items=%d status=%s tokens(in/out/total)=%s/%s/%s %.1fs",
                    p.name, p.model, n_items, status, pt, ot, tt, latency)

    # ------------------------------------------------------------------ batches
    def _run_batch(self, batch: list[tuple[str, NewsItem]]
                   ) -> dict[str, tuple[NewsClassification, LLMProvider, bool]]:
        """Classify one batch (by text hash) -> (label, provider, from_cache); re-sends missing ids, falls back on
        provider errors. After a fallback, labels that provider gave the same texts before are reused."""
        out: dict[str, tuple[NewsClassification, LLMProvider, bool]] = {}
        pending = list(batch)
        rounds = 0
        cache_checked = 0  # slot index whose cache was already read (the primary's is read in classify())
        while pending and (slot := self._current()) is not None:
            if self._slot_idx != cache_checked:
                cache_checked = self._slot_idx
                hits = self.cached_labels([h for h, _ in pending], [slot])
                out.update({h: (lb, prov, True) for h, (lb, prov) in hits.items()})
                self.stats.cache_hits += len(hits)
                pending = [(h, it) for h, it in pending if h not in hits]
                if not pending:
                    break
            short = [(f"n{i + 1}", item) for i, (_, item) in enumerate(pending)]
            by_short = {sid: pending[i] for i, (sid, _) in enumerate(short)}
            try:
                text = self._call(slot, build_prompt(self.template, short), len(short))
            except (QuotaExhausted, ProviderFailed, FatalError, ProviderUnavailable) as exc:
                self._advance(exc)
                rounds = 0
                continue
            valid, missing, extra = parse_batch_answer(text, list(by_short))
            self.stats.extra_ids += extra
            for sid, label in valid.items():
                t_hash, _ = by_short[sid]
                self.cache.put(self._key(t_hash, slot.provider.model), t_hash, slot.provider.name,
                               slot.provider.model, self.prompt_version, label)
                out[t_hash] = (label, slot.provider, False)
            pending = [by_short[sid] for sid in missing]
            if pending:
                rounds += 1
                if rounds > self.max_resend_rounds:
                    logger.warning("%d articles still without a valid label after %d re-sends",
                                   len(pending), self.max_resend_rounds)
                    break
                self.stats.resent_ids += len(pending)
                logger.info("Re-sending %d missing/invalid ids (round %d)", len(pending), rounds)
        return out

    def classify(self, items: list[NewsItem]) -> list[StoredLabel]:
        """Label `items` (cache first); returns one StoredLabel per item that got a label."""
        self.stats = RunStats(items=len(items))
        by_hash: dict[str, NewsItem] = {}
        hash_of: dict[str, str] = {}
        for item in items:
            h = text_hash(item.title, item.description)
            hash_of[item.news_id] = h
            by_hash.setdefault(h, item)
        self.stats.unique_texts = len(by_hash)

        # Only the PRIMARY provider's cache is read up front: a label from a fallback (e.g. Ollama, while Gemini was
        # out of quota) is not reused forever. The text goes to the primary again, and the fallback's cached label
        # is served only if this run falls back to it too (see _run_batch).
        results: dict[str, tuple[NewsClassification, LLMProvider, bool]] = {}
        for h, (label, prov) in self.cached_labels(list(by_hash), self.slots[:1]).items():
            results[h] = (label, prov, True)
        self.stats.cache_hits = len(results)

        todo = [(h, it) for h, it in by_hash.items() if h not in results]
        for i in range(0, len(todo), self.batch_size):
            if self._current() is None:
                break
            results.update(self._run_batch(todo[i:i + self.batch_size]))
        self.stats.classified = len(results) - self.stats.cache_hits
        self.stats.failed = len(by_hash) - len(results)

        stamp = self._now().replace(tzinfo=None)
        out: list[StoredLabel] = []
        for item in items:
            h = hash_of[item.news_id]
            if h not in results:
                continue
            label, prov, cached = results[h]
            out.append(StoredLabel(
                news_id=item.news_id, prompt_version=self.prompt_version, label=label,
                numbers_grounded=numbers_grounded(label.rationale, item), provider=prov.name,
                model=prov.model, prompt_sha=self.prompt_sha, text_hash=h, from_cache=cached,
                labeled_at_utc=stamp))
        return out
