"""Unit tests for enrichment.ratelimit and enrichment.providers (fake clock, fake Gemini client, fake HTTP)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import requests
from google.genai import errors

from enrichment.cache import LabelCache
from enrichment.providers import (
    FatalError,
    GeminiProvider,
    OllamaProvider,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    TransientError,
    classify_gemini_429,
    redact,
)
from enrichment.ratelimit import RateLimiter, backoff_delay
from tests.enrichment_fakes import FakeClock, FakeProvider, items_factory, make_classifier

SECRET = "SEGREDO"


# ------------------------------------------------------------------ RateLimiter
def test_rate_limiter_allows_rpm_calls_then_waits_for_the_window():
    clock = FakeClock(0.0)
    rl = RateLimiter(3, clock=clock, sleep=clock.sleep)
    assert [rl.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    assert rl.wait_time() == 60.0
    assert rl.acquire() == 60.0 and clock.t == 60.0


def test_rate_limiter_sliding_window():
    clock = FakeClock(0.0)
    rl = RateLimiter(2, clock=clock, sleep=clock.sleep)
    rl.acquire()
    clock.t = 30.0
    rl.acquire()
    clock.t = 45.0
    assert rl.wait_time() == 15.0          # oldest call (t=0) leaves the window at t=60
    rl.acquire()
    assert clock.t == 60.0 and rl.wait_time() == 30.0


def test_rate_limiter_never_exceeds_rpm_in_any_window():
    clock = FakeClock(0.0)
    rl = RateLimiter(10, clock=clock, sleep=clock.sleep)
    stamps = []
    for _ in range(35):
        rl.acquire()
        stamps.append(clock.t)
    for t in stamps:
        assert sum(1 for s in stamps if t <= s < t + 60) <= 10


def test_rate_limiter_rejects_zero_rpm():
    with pytest.raises(ValueError):
        RateLimiter(0)


# ------------------------------------------------------------------ backoff_delay
def test_backoff_grows_exponentially_and_is_capped():
    d = [backoff_delay(a, 2.0, 30.0, rng=lambda: 0.0) for a in range(1, 7)]
    assert d == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


def test_backoff_jitter_is_at_most_50_percent_and_still_capped():
    assert backoff_delay(1, 2.0, 90.0, rng=lambda: 1.0) == 3.0
    assert backoff_delay(10, 2.0, 90.0, rng=lambda: 1.0) == 90.0


def test_backoff_respects_larger_retry_after_but_not_above_cap():
    assert backoff_delay(1, 2.0, 90.0, retry_after_s=37.5, rng=lambda: 0.0) == 37.5
    assert backoff_delay(4, 2.0, 90.0, retry_after_s=1.0, rng=lambda: 0.0) == 16.0
    assert backoff_delay(1, 2.0, 90.0, retry_after_s=500.0, rng=lambda: 0.0) == 90.0


# ------------------------------------------------------------------ classify_gemini_429
def _body(*details):
    return {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": list(details)}}


RETRY = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "23s"}


def _quota(qid, value="15"):
    return {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": qid, "quotaValue": value}]}


def test_429_per_minute_is_rate_limited_with_retry_after():
    err = classify_gemini_429(_body(_quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), RETRY), "m")
    assert isinstance(err, RateLimited) and err.retry_after_s == 23.0


def test_429_per_day_is_quota_exhausted():
    err = classify_gemini_429(_body(_quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"), RETRY), "m")
    assert isinstance(err, QuotaExhausted) and not isinstance(err, RateLimited)


def test_429_quota_value_zero_is_quota_exhausted():
    err = classify_gemini_429(_body(_quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "0")), "m")
    assert isinstance(err, QuotaExhausted)


@pytest.mark.parametrize("details", [None, "text", [], {}, _body(), [_body(RETRY)], {"error": "x"}])
def test_429_odd_bodies_default_to_rate_limited(details):
    err = classify_gemini_429(details, "m")
    assert isinstance(err, RateLimited)
    if details == [_body(RETRY)]:
        assert err.retry_after_s == 23.0


def test_429_bad_retry_delay_is_ignored():
    err = classify_gemini_429(_body({"@type": "x.RetryInfo", "retryDelay": "soon"}), "m")
    assert isinstance(err, RateLimited) and err.retry_after_s is None


# ------------------------------------------------------------------ GeminiProvider with a fake client
class FakeModels:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def _gemini(outcome, model="gemini-3.5-flash-lite"):
    client = SimpleNamespace(models=FakeModels(outcome))
    return GeminiProvider(model, api_key=SECRET, client=client), client


def _api_error(code, body):
    return errors.APIError(code, body)


def test_gemini_ok_returns_text_and_usage():
    usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15)
    p, client = _gemini(SimpleNamespace(text='{"labels": []}', usage_metadata=usage))
    r = p.generate_json("prompt", {"type": "object"})
    assert r.text == '{"labels": []}' and (r.prompt_tokens, r.output_tokens, r.total_tokens) == (10, 5, 15)
    model, contents, config = client.models.calls[0]
    assert model == "gemini-3.5-flash-lite" and contents == "prompt"
    assert config.response_mime_type == "application/json" and config.temperature == 0.0
    assert config.response_json_schema == {"type": "object"} and config.thinking_config is not None


def test_gemini_2_models_get_no_thinking_level():
    p, client = _gemini(SimpleNamespace(text="{}", usage_metadata=None), model="gemini-2.5-flash")
    p.generate_json("x", {})
    assert client.models.calls[0][2].thinking_config is None


def test_gemini_empty_text_is_transient():
    p, _ = _gemini(SimpleNamespace(text=None, usage_metadata=None))
    with pytest.raises(TransientError):
        p.generate_json("x", {})


def test_gemini_429_per_minute_and_per_day():
    p, _ = _gemini(_api_error(429, _body(_quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), RETRY)))
    with pytest.raises(RateLimited) as ei:
        p.generate_json("x", {})
    assert ei.value.retry_after_s == 23.0
    p, _ = _gemini(_api_error(429, _body(_quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))))
    with pytest.raises(QuotaExhausted):
        p.generate_json("x", {})


@pytest.mark.parametrize("code,exc", [(500, TransientError), (503, TransientError), (400, FatalError),
                                      (403, FatalError), (404, FatalError)])
def test_gemini_http_errors_map_to_kinds(code, exc):
    p, _ = _gemini(_api_error(code, {"error": {"code": code, "message": "boom", "status": "X"}}))
    with pytest.raises(exc):
        p.generate_json("x", {})


def test_gemini_network_error_is_transient():
    p, _ = _gemini(TimeoutError("read timed out"))
    with pytest.raises(TransientError):
        p.generate_json("x", {})


def test_gemini_without_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderUnavailable):
        GeminiProvider("gemini-3.5-flash-lite").check_available()
    with pytest.raises(ProviderUnavailable):
        GeminiProvider("gemini-3.5-flash-lite", api_key="").generate_json("x", {})


# ------------------------------------------------------------------ secrets never leak
LEAKY = [
    _api_error(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                               "message": f"API key {SECRET} not valid. url=https://x/v1?key={SECRET}&alt=json"}}),
    _api_error(429, _body(_quota("PerDay")) | {"note": SECRET}),
    _api_error(500, {"error": {"code": 500, "message": f"internal {SECRET}"}}),
    ConnectionError(f"GET https://generativelanguage.googleapis.com/v1beta/models?key={SECRET} failed"),
]


@pytest.mark.parametrize("outcome", LEAKY)
def test_secret_absent_from_error_message_and_chain(outcome):
    p, _ = _gemini(outcome)
    with pytest.raises(Exception) as ei:
        p.generate_json("x", {})
    assert SECRET not in str(ei.value) and SECRET not in repr(ei.value)
    assert ei.value.__cause__ is None and ei.value.__suppress_context__  # `from None`: the raw error is not chained


def test_secret_absent_from_repr():
    p, _ = _gemini(None)
    assert SECRET not in repr(p) and SECRET not in str(p)


def test_redact_handles_key_param_and_values():
    assert redact(f"a {SECRET} b ?key=abc123&x=1 &KEY=zzz", [SECRET, None, ""]) == "a *** b ?key=***&x=1 &KEY=***"


def test_secret_absent_from_logs_and_sqlite(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    cache = LabelCache(tmp_path / "c.sqlite")
    gemini, _ = _gemini(LEAKY[0])
    ollama = FakeProvider(name="ollama", model="qwen-fake")
    clf = make_classifier(cache, gemini, ollama)  # type: ignore[arg-type]
    out = clf.classify(items_factory(3))
    assert len(out) == 3 and "fatal" in caplog.text
    assert SECRET not in caplog.text
    assert SECRET.encode() not in (tmp_path / "c.sqlite").read_bytes()
    assert all(SECRET not in str(lb) for lb in out)


# ------------------------------------------------------------------ Ollama with fake HTTP
class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, tags=None, post=None):
        self.tags = tags if tags is not None else FakeResp(payload={"models": [{"name": "qwen2.5:7b-instruct"}]})
        self.post_outcome = post
        self.bodies = []
        self.timeouts = []

    def get(self, url, timeout):
        self.timeouts.append(timeout)
        if isinstance(self.tags, BaseException):
            raise self.tags
        return self.tags

    def post(self, url, json, timeout):
        self.bodies.append(json)
        self.timeouts.append(timeout)
        if isinstance(self.post_outcome, BaseException):
            raise self.post_outcome
        return self.post_outcome


def test_ollama_ok_sends_schema_and_reads_usage():
    s = FakeSession(post=FakeResp(payload={"message": {"content": "{}"}, "prompt_eval_count": 7, "eval_count": 3}))
    p = OllamaProvider("qwen2.5:7b-instruct", session=s, timeout_s=12)
    r = p.generate_json("prompt", {"type": "object"})
    assert r.text == "{}" and r.total_tokens == 10
    assert s.bodies[0]["format"] == {"type": "object"} and s.bodies[0]["stream"] is False
    assert s.timeouts == [5, 12]  # every HTTP call has a timeout


@pytest.mark.parametrize("tags", [requests.ConnectionError("refused"), FakeResp(status=500),
                                  FakeResp(payload=None), FakeResp(payload={"models": [{"name": "llama3"}]})])
def test_ollama_not_running_or_model_missing_is_unavailable(tags):
    with pytest.raises(ProviderUnavailable):
        OllamaProvider("qwen2.5:7b-instruct", session=FakeSession(tags=tags)).check_available()


def test_ollama_latest_tag_is_accepted():
    s = FakeSession(tags=FakeResp(payload={"models": [{"name": "llama3:latest"}]}))
    OllamaProvider("llama3", session=s).check_available()


@pytest.mark.parametrize("post,exc", [
    (requests.ConnectionError("refused"), ProviderUnavailable),
    (requests.Timeout("slow"), TransientError),
    (FakeResp(status=500), TransientError),
    (FakeResp(status=400, text="bad"), FatalError),
    (FakeResp(payload={"oops": 1}), TransientError),
    (FakeResp(payload=None), TransientError),
])
def test_ollama_errors_map_to_kinds(post, exc):
    with pytest.raises(exc):
        OllamaProvider("qwen2.5:7b-instruct", session=FakeSession(post=post)).generate_json("x", {})
