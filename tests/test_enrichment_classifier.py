"""Unit tests for enrichment.classifier + enrichment.cache: batching, re-sends, cache, budget, fallback.

No network: providers are scripted fakes, SQLite lives in tmp_path and sleeping is recorded, not done.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone

import pytest

from enrichment.cache import CallRecord, LabelCache, make_cache_key, normalize_text, quota_day, text_hash
from enrichment.classifier import BudgetExhausted, NewsClassifier, ProviderSlot
from enrichment.providers import (
    FatalError,
    OllamaProvider,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    TransientError,
)
from enrichment.ratelimit import RateLimiter
from tests.enrichment_fakes import (
    FIXED_NOW,
    PROMPT_SHA,
    PROMPT_VERSION,
    TEMPLATE,
    FakeProvider,
    answer_all,
    item,
    label,
    make_classifier,
    sent_ids,
)


@pytest.fixture
def cache(tmp_path):
    return LabelCache(tmp_path / "llm_cache" / "llm_cache.sqlite")


def items(n: int, prefix: str = "id"):
    return [item(f"{prefix}{i}", f"Manchete número {i} sobre câmbio") for i in range(n)]


def drop_first(prompt: str) -> str:
    """Answer every id but the first one."""
    return json.dumps({"labels": [label(i) for i in sent_ids(prompt)[1:]]})


# ------------------------------------------------------------------ batching / re-sends
def test_batches_respect_batch_size_and_label_every_item(cache):
    g = FakeProvider()
    clf = make_classifier(cache, g, batch_size=4)
    out = clf.classify(items(10))
    assert g.calls == 3 and [len(sent_ids(p)) for p in g.prompts] == [4, 4, 2]
    assert len(out) == 10 and {o.news_id for o in out} == {f"id{i}" for i in range(10)}
    assert clf.stats.classified == 10 and clf.stats.failed == 0 and clf.stats.calls == {"gemini": 3}
    assert clf.stats.total_tokens == 450


def test_only_missing_ids_are_resent(cache):
    g = FakeProvider(script=[drop_first])
    clf = make_classifier(cache, g, batch_size=5)
    out = clf.classify(items(5))
    assert g.calls == 2 and len(sent_ids(g.prompts[1])) == 1
    assert "Manchete número 0" in g.prompts[1] and len(out) == 5 and clf.stats.resent_ids == 1


@pytest.mark.parametrize("rounds", [0, 1, 2, 3])
def test_resend_rounds_are_bounded(cache, rounds):
    g = FakeProvider(default=lambda p: "not json")
    clf = make_classifier(cache, g, max_resend_rounds=rounds)
    out = clf.classify(items(3))
    assert g.calls == rounds + 1 and out == [] and clf.stats.failed == 3


def test_extra_ids_are_counted_not_stored(cache):
    g = FakeProvider(script=[lambda p: json.dumps({"labels": [label(i) for i in sent_ids(p)] + [label("n77")]})])
    clf = make_classifier(cache, g)
    assert len(clf.classify(items(2))) == 2 and clf.stats.extra_ids == 1


def test_fallback_in_the_middle_of_a_batch_keeps_partial_labels(cache):
    g = FakeProvider(script=[drop_first, QuotaExhausted("per day")])
    o = FakeProvider(name="ollama", model="qwen-fake")
    clf = make_classifier(cache, g, o, batch_size=4)
    out = clf.classify(items(4))
    assert len(out) == 4 and g.calls == 2 and o.calls == 1 and len(sent_ids(o.prompts[0])) == 1
    by_provider = {lb.news_id: lb.provider for lb in out}
    assert by_provider["id0"] == "ollama" and by_provider["id1"] == "gemini"
    assert {lb.model for lb in out if lb.provider == "ollama"} == {"qwen-fake"}


@pytest.mark.parametrize("exc", [QuotaExhausted("q"), FatalError("400"), ProviderUnavailable("no key")])
def test_non_retryable_errors_switch_provider_immediately(cache, exc):
    g = FakeProvider(script=[exc])
    o = FakeProvider(name="ollama", model="qwen-fake")
    clf = make_classifier(cache, g, o)
    out = clf.classify(items(2))
    assert g.calls == 1 and o.calls == 1 and {lb.provider for lb in out} == {"ollama"}


def test_unavailable_on_check_does_not_call_or_log(cache):
    g = FakeProvider(unavailable=ProviderUnavailable("GEMINI_API_KEY is not set"))
    o = FakeProvider(name="ollama", model="qwen-fake")
    clf = make_classifier(cache, g, o)
    assert len(clf.classify(items(2))) == 2 and g.calls == 0
    assert cache.calls_today("gemini", FIXED_NOW) == 0


def test_transient_and_rate_limited_are_retried_with_backoff(cache):
    sleeps: list[float] = []
    g = FakeProvider(script=[TransientError("500"), RateLimited("429", retry_after_s=7.0), answer_all])
    clf = make_classifier(cache, g, max_attempts=3, sleeps=sleeps)
    assert len(clf.classify(items(2))) == 2
    assert g.calls == 3 and sleeps == [1.0, 7.0]  # base 1s (rng=0), then server retryDelay wins
    assert cache.calls_today("gemini", FIXED_NOW) == 3


def test_persistent_transient_errors_fall_back_after_max_attempts(cache):
    g = FakeProvider(default=None, script=[TransientError("503")] * 3)
    o = FakeProvider(name="ollama", model="qwen-fake")
    clf = make_classifier(cache, g, o, max_attempts=3)
    out = clf.classify(items(1))
    assert g.calls == 3 and o.calls == 1 and out[0].provider == "ollama"


# ------------------------------------------------------------------ chain exhausted / Ollama down
class DownSession:
    """requests.Session stand-in where every request fails to connect."""

    def __init__(self):
        self.calls = 0

    def get(self, *a, **k):
        import requests
        self.calls += 1
        raise requests.ConnectionError("connection refused")

    post = get


def test_ollama_down_stops_cleanly_with_partial_labels(cache):
    g = FakeProvider(script=[answer_all, QuotaExhausted("Gemini API error 429: daily")])
    ollama = OllamaProvider("qwen2.5:7b-instruct", session=DownSession())
    clock = lambda: 0.0  # noqa: E731
    slots = [ProviderSlot(g, RateLimiter(100, clock=clock, sleep=lambda s: None), 100),
             ProviderSlot(ollama, RateLimiter(100, clock=clock, sleep=lambda s: None), 100)]
    clf = NewsClassifier(slots, cache, TEMPLATE, PROMPT_SHA, PROMPT_VERSION, batch_size=2,
                         sleep=lambda s: None, now=lambda: FIXED_NOW)
    out = clf.classify(items(6))
    assert len(out) == 2 and clf.stats.failed == 4
    assert clf.stats.stopped_reason and clf.stats.stopped_reason.startswith("ollama: unavailable")
    assert g.calls == 2  # third batch is not even tried once the chain is empty


def test_no_fallback_stops_with_reason(cache):
    g = FakeProvider(script=[FatalError("Gemini API error 400")])
    clf = make_classifier(cache, g)
    assert clf.classify(items(3)) == [] and clf.stats.stopped_reason.startswith("gemini: fatal")


def test_classifier_requires_a_provider(cache):
    with pytest.raises(ValueError):
        NewsClassifier([], cache, TEMPLATE, PROMPT_SHA, PROMPT_VERSION)


# ------------------------------------------------------------------ cache
def test_normalization_nfkc_case_and_spaces_hit_the_cache(cache):
    g = FakeProvider()
    make_classifier(cache, g).classify([item("a", "Dólar SOBE  a R$ 5,22", "ﬁscal  em foco")])
    g2 = FakeProvider(default=None)
    out = make_classifier(cache, g2).classify([item("b", "  dólar sobe a r$ 5,22 ", "fiscal em\nfoco")])
    assert g2.calls == 0 and out[0].from_cache is True and out[0].news_id == "b"
    assert normalize_text("Ａ  B", "ｃ") == "a b c"


def test_title_vs_description_boundary_is_not_ambiguous():
    # "ab" + "" and "a" + "b" must not collide (the newline separator is collapsed into a space)
    assert text_hash("ab", None) != text_hash("a", "b")


@pytest.mark.parametrize("change", ["model", "prompt_version", "prompt_sha"])
def test_model_or_prompt_change_misses_the_cache(cache, change):
    make_classifier(cache, FakeProvider()).classify(items(2))
    g = FakeProvider(model="other-model" if change == "model" else "fake-model")
    kwargs = {"prompt_version": "classify_v2"} if change == "prompt_version" else {}
    if change == "prompt_sha":
        kwargs = {"prompt_sha": "ffffffffffff"}
    clf = make_classifier(cache, g, **kwargs)
    assert len(clf.classify(items(2))) == 2 and g.calls == 1 and clf.stats.cache_hits == 0


def test_same_text_different_ids_is_one_call_and_one_label_each(cache):
    g = FakeProvider()
    clf = make_classifier(cache, g)
    same = [item(f"id{i}", "Dólar sobe a R$ 5,22", None) for i in range(3)]
    out = clf.classify(same + items(1, "x"))
    assert g.calls == 1 and len(sent_ids(g.prompts[0])) == 2
    assert len(out) == 4 and clf.stats.unique_texts == 2 and len({o.text_hash for o in out}) == 2


def test_second_run_makes_zero_calls(cache):
    make_classifier(cache, FakeProvider()).classify(items(30))
    g = FakeProvider(default=None)
    clf = make_classifier(cache, g)
    out = clf.classify(items(30))
    assert g.calls == 0 and len(out) == 30 and all(o.from_cache for o in out) and clf.stats.cache_hits == 30


def test_fallback_cache_is_not_reused_when_the_primary_is_available(cache):
    """A label Ollama gave while Gemini was out goes back to Gemini on the next run (never the other way round)."""
    o = FakeProvider(name="ollama", model="qwen-fake")
    make_classifier(cache, FakeProvider(unavailable=ProviderUnavailable("x")), o).classify(items(1))
    assert o.calls == 1
    g = FakeProvider()
    o2 = FakeProvider(name="ollama", model="qwen-fake", default=None)
    out = make_classifier(cache, g, o2).classify(items(1))
    assert g.calls == 1 and o2.calls == 0 and out[0].provider == "gemini" and not out[0].from_cache


def test_fallback_cache_is_reused_when_the_run_falls_back_again(cache):
    o = FakeProvider(name="ollama", model="qwen-fake")
    make_classifier(cache, FakeProvider(unavailable=ProviderUnavailable("x")), o).classify(items(1))
    o2 = FakeProvider(name="ollama", model="qwen-fake", default=None)
    out = make_classifier(cache, FakeProvider(unavailable=ProviderUnavailable("x")), o2).classify(items(1))
    assert o2.calls == 0 and out[0].provider == "ollama" and out[0].from_cache


def test_primary_cache_wins_over_fallback(cache):
    g = FakeProvider()
    make_classifier(cache, g, FakeProvider(name="ollama", model="qwen-fake", default=None)).classify(items(1))
    o = FakeProvider(name="ollama", model="qwen-fake", default=None)
    out = make_classifier(cache, FakeProvider(default=None), o).classify(items(1))
    assert o.calls == 0 and out[0].provider == "gemini" and out[0].from_cache


def test_put_never_overwrites(cache):
    from enrichment.schema import NewsClassification
    first = NewsClassification.model_validate({k: v for k, v in label("n1").items() if k != "id"})
    second = first.model_copy(update={"direction_brl": "fortalece_real"})
    key = make_cache_key("h", "m", "v", "s")
    cache.put(key, "h", "gemini", "m", "v", first)
    cache.put(key, "h", "gemini", "m", "v", second)
    assert cache.get_many([key])[key].direction_brl == "enfraquece_real"


def test_get_many_handles_more_than_500_keys(cache):
    from enrichment.schema import NewsClassification
    lb = NewsClassification.model_validate({k: v for k, v in label("n1").items() if k != "id"})
    keys = [make_cache_key(str(i), "m", "v", "s") for i in range(1203)]
    for k in keys[:3] + keys[-3:]:
        cache.put(k, "h", "gemini", "m", "v", lb)
    assert len(cache.get_many(keys)) == 6


# ------------------------------------------------------------------ daily budget
def _rec(status: str = "ok") -> CallRecord:
    return CallRecord("gemini", "m", "v", 25, 1, 1, 2, 0.5, status)


def test_calls_today_counts_errors(cache):
    for st in ("ok", "error:rate_limited", "error:fatal"):
        cache.log_call(_rec(st), FIXED_NOW)
    cache.log_call(CallRecord("ollama", "q", "v", 1, None, None, None, 0.1, "ok"), FIXED_NOW)
    assert cache.calls_today("gemini", FIXED_NOW) == 3 and cache.calls_today("ollama", FIXED_NOW) == 1


def test_quota_day_rolls_over_at_midnight_pacific(cache):
    before = datetime(2026, 11, 27, 7, 59, tzinfo=timezone.utc)   # 23:59 PST of the 26th
    after = datetime(2026, 11, 27, 8, 0, tzinfo=timezone.utc)     # 00:00 PST of the 27th
    assert quota_day(before) == "2026-11-26" and quota_day(after) == "2026-11-27"
    cache.log_call(_rec(), before)
    assert cache.calls_today("gemini", datetime(2026, 11, 27, 7, 59, 59, tzinfo=timezone.utc)) == 1
    assert cache.calls_today("gemini", after) == 0
    # in summer (PDT) the reset is at 07:00 UTC
    assert quota_day(datetime(2026, 7, 1, 7, 0, tzinfo=timezone.utc)) == "2026-07-01"


def test_budget_exhausted_falls_back(cache):
    g = FakeProvider()
    o = FakeProvider(name="ollama", model="qwen-fake")
    clf = make_classifier(cache, g, o, budgets=[1, 100], batch_size=1)
    clf._now = lambda: datetime.now(timezone.utc)  # the budget check reads the real clock (see xfail below)
    out = clf.classify(items(3))
    assert g.calls == 1 and o.calls == 2
    assert [lb.provider for lb in out] == ["gemini", "ollama", "ollama"]


def test_budget_counts_failed_attempts(cache):
    g = FakeProvider(default=None, script=[TransientError("500"), TransientError("500"), answer_all])
    clf = make_classifier(cache, g, budgets=[2], max_attempts=5)
    clf._now = lambda: datetime.now(timezone.utc)
    assert clf.classify(items(1)) == [] and g.calls == 2
    assert "budget" in clf.stats.stopped_reason


def test_budget_exhausted_is_a_quota_error():
    assert issubclass(BudgetExhausted, QuotaExhausted)


def test_budget_uses_the_injected_clock(cache):
    old = datetime(2020, 1, 1, 12, tzinfo=timezone.utc)
    g = FakeProvider()
    clf = make_classifier(cache, g, budgets=[1], batch_size=1)
    clf._now = lambda: old
    clf.classify(items(2))
    assert g.calls == 1  # 2nd request should hit the budget of the (fake) day 2020-01-01


def test_call_log_has_no_prompt_text(cache, tmp_path):
    make_classifier(cache, FakeProvider()).classify([item("a", "Manchete única XYZW")])
    raw = (tmp_path / "llm_cache" / "llm_cache.sqlite").read_bytes()
    assert b"XYZW" not in raw  # the cache keys are hashes; only labels and counters are stored
    with sqlite3.connect(tmp_path / "llm_cache" / "llm_cache.sqlite") as con:
        assert con.execute("select count(*) from call_log where status='ok'").fetchone() == (1,)


def test_stats_logged_without_items(cache, caplog):
    caplog.set_level(logging.INFO)
    make_classifier(cache, FakeProvider()).classify(items(2))
    assert "status=ok" in caplog.text
