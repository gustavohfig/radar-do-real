"""Unit tests for ingestion.common (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from ingestion import common
from ingestion.common import HttpError, RetryPolicy, get_with_retry, redact_url, write_immutable_json


class FakeSession:
    """Returns canned responses (or raises) in order and counts calls."""

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        assert timeout is not None, "HTTP calls must always set a timeout"
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def resp(status: int, text: str, ctype: str = "application/json", url: str = "https://x/y?a=1") -> SimpleNamespace:
    return SimpleNamespace(status_code=status, text=text, headers={"Content-Type": ctype}, url=url)


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(common.time, "sleep", lambda s: sleeps.append(s))
    return sleeps


FAST = RetryPolicy(attempts=3, base_delay_s=0.01, max_delay_s=0.02)


# ---- redact_url -------------------------------------------------------------

@pytest.mark.parametrize("param", ["api_key", "API_KEY", "apikey", "key", "token", "access_token"])
def test_redact_url_hides_secret_params(param):
    out = redact_url(f"https://api.example.com/x?series_id=DEXBZUS&{param}=SUPERSECRET&file_type=json")
    assert "SUPERSECRET" not in out
    assert "series_id=DEXBZUS" in out and "file_type=json" in out


def test_redact_url_keeps_non_secret_and_dates():
    url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados?formato=json&dataInicial=01/01/2020"
    assert redact_url(url) == url


def test_redact_url_without_query():
    assert redact_url("https://a.b/c") == "https://a.b/c"


# ---- get_with_retry ---------------------------------------------------------

def test_200_json_returns_immediately(no_sleep):
    s = FakeSession([resp(200, "[]")])
    r = get_with_retry(s, "https://x/y", {}, policy=FAST)
    assert r.status == 200 and r.json() == [] and s.calls == 1 and no_sleep == []


def test_200_html_is_retried_then_succeeds(no_sleep):
    s = FakeSession([resp(200, "<html>Requisicao invalida</html>", "text/html"), resp(200, "[1]")])
    r = get_with_retry(s, "https://x/y", {}, policy=FAST)
    assert r.json() == [1] and s.calls == 2 and len(no_sleep) == 1


def test_200_html_exhausts_attempts(no_sleep):
    s = FakeSession([resp(200, "<html/>", "text/html")] * 3)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        get_with_retry(s, "https://x/y", {}, policy=FAST)
    assert s.calls == 3 and len(no_sleep) == 2  # no sleep after the last attempt


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_status(no_sleep, status):
    s = FakeSession([resp(status, "err"), resp(200, "[]")])
    assert get_with_retry(s, "https://x/y", {}, policy=FAST).status == 200
    assert s.calls == 2


@pytest.mark.parametrize("status", [400, 403, 406])
def test_client_errors_not_retried(no_sleep, status):
    s = FakeSession([resp(status, '{"erro": "x"}')])
    with pytest.raises(HttpError) as ei:
        get_with_retry(s, "https://x/y", {}, policy=FAST)
    assert ei.value.status == status and s.calls == 1 and no_sleep == []


def test_404_returned_when_in_ok_status(no_sleep):
    s = FakeSession([resp(404, '{"erro": {"detail": "Value(s) not found"}}')])
    r = get_with_retry(s, "https://x/y", {}, policy=FAST, ok_status=frozenset({200, 404}))
    assert r.status == 404 and s.calls == 1


@pytest.mark.parametrize("body", ['[{"data": "24/11/2026", "valor": "5.7', "", "{", "[1,]"])
def test_200_invalid_json_is_retried_then_succeeds(no_sleep, body):
    s = FakeSession([resp(200, body), resp(200, "[1]")])
    r = get_with_retry(s, "https://x/y", {}, policy=FAST)
    assert r.json() == [1] and s.calls == 2 and len(no_sleep) == 1


def test_200_truncated_json_exhausts_attempts_message_has_no_body(no_sleep):
    s = FakeSession([resp(200, '[{"data": "24/11/2026", "valor": "SECRETBODY')] * 3)
    with pytest.raises(RuntimeError, match="invalid JSON body") as ei:
        get_with_retry(s, "https://x/y?api_key=SUPERSECRET", {}, policy=FAST)
    assert "SECRETBODY" not in str(ei.value) and "SUPERSECRET" not in str(ei.value)
    assert s.calls == 3


def test_404_html_in_ok_status_fails_fast(no_sleep):
    s = FakeSession([resp(404, "<html>Not Found</html>", "text/html", url="https://x/y?api_key=SUPERSECRET")] * 3)
    with pytest.raises(HttpError) as ei:
        get_with_retry(s, "https://x/y", {}, policy=FAST, ok_status=frozenset({200, 404}))
    assert ei.value.status == 404 and s.calls == 1 and no_sleep == []
    assert "content-type" in str(ei.value) and "SUPERSECRET" not in str(ei.value)


def test_404_json_ctype_but_invalid_body_fails_fast(no_sleep):
    s = FakeSession([resp(404, "{trunc")] * 3)
    with pytest.raises(HttpError, match="invalid JSON"):
        get_with_retry(s, "https://x/y", {}, policy=FAST, ok_status=frozenset({200, 404}))
    assert s.calls == 1


def test_404_json_not_found_still_returned(no_sleep):
    body = '{"erro": {"statusCode": 404, "detail": "Value(s) not found"}}'
    s = FakeSession([resp(404, body, "application/json;charset=UTF-8")])
    r = get_with_retry(s, "https://x/y", {}, policy=FAST, ok_status=frozenset({200, 404}))
    assert r.status == 404 and r.json()["erro"]["statusCode"] == 404 and s.calls == 1


def test_expect_json_false_returns_non_json_body(no_sleep):
    s = FakeSession([resp(200, "a,b;1,2", "text/csv"), resp(200, "", "text/plain")])
    assert get_with_retry(s, "https://x/y", {}, policy=FAST, expect_json=False).text == "a,b;1,2"
    assert get_with_retry(s, "https://x/y", {}, policy=FAST, expect_json=False).text == ""
    assert s.calls == 2 and no_sleep == []


def test_network_exception_retried_and_message_has_no_secret(no_sleep):
    secret_exc = requests.ConnectionError("failed for https://x/y?api_key=SUPERSECRET")
    s = FakeSession([secret_exc] * 3)
    with pytest.raises(RuntimeError) as ei:
        get_with_retry(s, "https://x/y?api_key=SUPERSECRET", {}, policy=FAST)
    assert "SUPERSECRET" not in str(ei.value)
    assert "ConnectionError" in str(ei.value)
    assert s.calls == 3


def test_http_error_message_redacts_secret(no_sleep):
    s = FakeSession([resp(401, "unauthorized", url="https://x/y?api_key=SUPERSECRET")])
    with pytest.raises(HttpError) as ei:
        get_with_retry(s, "https://x/y", {"api_key": "SUPERSECRET"}, policy=FAST)
    assert "SUPERSECRET" not in str(ei.value)


def test_retry_warning_log_has_no_secret(no_sleep, caplog):
    s = FakeSession([resp(503, "x"), resp(200, "[]")])
    get_with_retry(s, "https://x/y?api_key=SUPERSECRET", {}, policy=FAST)
    assert "SUPERSECRET" not in caplog.text


def test_returned_url_is_redacted(no_sleep):
    s = FakeSession([resp(200, "[]", url="https://x/y?token=SUPERSECRET")])
    assert "SUPERSECRET" not in get_with_retry(s, "https://x/y", {}, policy=FAST).url


def test_retry_policy_delay_bounds():
    p = RetryPolicy(attempts=6, base_delay_s=10, max_delay_s=300)
    for attempt, cap in [(1, 10), (2, 20), (3, 40), (6, 300)]:
        for _ in range(50):
            assert cap / 2 <= p.delay(attempt) <= cap


# ---- write_immutable_json ---------------------------------------------------

def test_write_immutable_json_creates_and_refuses_overwrite(tmp_path: Path):
    path = tmp_path / "a" / "b.json"
    write_immutable_json(path, {"x": "ç"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"x": "ç"}
    with pytest.raises(FileExistsError):
        write_immutable_json(path, {"x": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"x": "ç"}
    assert not list(tmp_path.rglob("*.tmp"))
