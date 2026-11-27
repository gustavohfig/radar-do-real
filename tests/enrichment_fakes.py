"""Fakes shared by the enrichment tests: scripted LLM providers, fake clock and label builders."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from enrichment.cache import LabelCache
from enrichment.classifier import NewsClassifier, ProviderSlot
from enrichment.providers import LLMProvider, ProviderResponse
from enrichment.ratelimit import RateLimiter
from enrichment.schema import NewsItem

TEMPLATE = "PROMPT\n{news_json}"
PROMPT_SHA = "abc123def456"
PROMPT_VERSION = "classify_test"
FIXED_NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


def label(rid: str, **over: Any) -> dict[str, Any]:
    """A valid label row of the batch answer for short id `rid`."""
    row = {"id": rid, "relevance": 0.8, "direction_brl": "enfraquece_real", "confidence": 0.7,
           "topic": "fiscal_br", "horizon": "curto", "rationale": "Risco fiscal pressiona o real."}
    row.update(over)
    return row


def sent_ids(prompt: str) -> list[str]:
    """Short ids sent in a prompt (the JSON list is the last part of every template)."""
    return [rec["id"] for rec in json.loads(prompt[prompt.rindex("\n[\n") + 1:])]


def answer_all(prompt: str) -> str:
    """Responder that labels every id it received."""
    return json.dumps({"labels": [label(i) for i in sent_ids(prompt)]})


def item(news_id: str, title: str | None = None, description: str | None = None) -> NewsItem:
    return NewsItem(news_id=news_id, title=title or f"Notícia {news_id}", description=description)


@dataclass
class FakeProvider(LLMProvider):
    """Provider whose answers come from a script: each step is a str, an exception or a callable(prompt)."""

    name: str = "gemini"
    model: str = "fake-model"
    script: list[Any] = field(default_factory=list)
    default: Callable[[str], str] | None = answer_all
    unavailable: Exception | None = None
    prompts: list[str] = field(default_factory=list)

    def check_available(self) -> None:
        if self.unavailable is not None:
            raise self.unavailable

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> ProviderResponse:
        self.prompts.append(prompt)
        step = self.script.pop(0) if self.script else self.default
        if step is None:
            raise AssertionError("unexpected call")
        if isinstance(step, BaseException):
            raise step
        text = step(prompt) if callable(step) else step
        return ProviderResponse(text=text, prompt_tokens=100, output_tokens=50, total_tokens=150)

    @property
    def calls(self) -> int:
        return len(self.prompts)


class FakeClock:
    """Monotonic clock advanced only by `sleep`."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make_classifier(cache: LabelCache, *providers: FakeProvider, budgets: list[int] | None = None,
                    batch_size: int = 25, max_resend_rounds: int = 2, max_attempts: int = 3,
                    prompt_sha: str = PROMPT_SHA, prompt_version: str = PROMPT_VERSION,
                    sleeps: list[float] | None = None) -> NewsClassifier:
    """Classifier over fake providers, a fake clock and no real sleeping."""
    budgets = budgets or [1000] * len(providers)
    clock = FakeClock()
    slots = [ProviderSlot(p, RateLimiter(1000, clock=clock, sleep=clock.sleep), b) for p, b in zip(providers, budgets)]
    record = sleeps.append if sleeps is not None else (lambda s: None)
    return NewsClassifier(slots, cache, TEMPLATE, prompt_sha, prompt_version, batch_size=batch_size,
                          max_attempts=max_attempts, max_resend_rounds=max_resend_rounds,
                          backoff_base_s=1.0, backoff_max_s=30.0, sleep=record, rng=lambda: 0.0,
                          now=lambda: FIXED_NOW)


def items_factory(n: int, prefix: str = "id") -> list[NewsItem]:
    """`n` distinct articles."""
    return [item(f"{prefix}{i}", f"Manchete número {i} sobre câmbio") for i in range(n)]
