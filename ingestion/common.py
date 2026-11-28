"""Shared helpers for ingestion modules: paths, logging, HTTP with retry, DuckDB."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import duckdb
import requests

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
BRONZE_DIR: Path = DATA_DIR / "bronze"
DEFAULT_DB_PATH: Path = DATA_DIR / "radar.duckdb"

# Business calendar timezone: "today" for request ranges and bronze file names is the
# Brazilian calendar date, in every source (instants such as loaded_at stay in UTC).
BR_TZ = ZoneInfo("America/Sao_Paulo")

USER_AGENT = "radar-do-real/0.1 (+https://github.com/gustavohfig/radar-do-real)"

# Query-string parameters that must never be logged or persisted.
_SECRET_PARAMS = {"api_key", "apikey", "key", "token", "access_token"}

logger = logging.getLogger(__name__)


def today_br() -> date:
    """Current calendar date in America/Sao_Paulo."""
    return datetime.now(BR_TZ).date()


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once for CLI entry points."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def redact_url(url: str) -> str:
    """Return the URL with any secret query parameter value replaced by '***'."""
    parts = urlsplit(url)
    query = [
        (k, "***" if k.lower() in _SECRET_PARAMS else v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit(parts._replace(query=urlencode(query, safe="/*")))


class HttpError(RuntimeError):
    """Non-retryable HTTP failure (message never contains secrets)."""

    def __init__(self, status: int, url: str, detail: str) -> None:
        super().__init__(f"HTTP {status} for {redact_url(url)}: {detail[:300]}")
        self.status = status


class RetriesExhausted(RuntimeError):
    """Every attempt of get_with_retry hit a transient failure (429/5xx, network error, bad
    2xx body). `last_error` is the last cause, already free of secrets (status or class name)."""

    def __init__(self, url: str, attempts: int, last_error: str) -> None:
        super().__init__(f"GET {redact_url(url)} failed after {attempts} attempts: {last_error}")
        self.attempts = attempts
        self.last_error = last_error


# Sentinel for "body not parsed yet" (None is a valid parsed JSON value).
_UNPARSED: Any = object()


@dataclass(frozen=True)
class HttpResponse:
    """Minimal response snapshot kept for bronze persistence.

    `parsed` optionally carries the already-decoded JSON body (get_with_retry fills it, so
    the body is parsed once per request); it is excluded from equality and repr.

    Do not derive a response with `dataclasses.replace(resp, text=...)`: it would carry the
    old `parsed` along, so `.json()` would return a body that no longer matches `text`.
    Build a new HttpResponse (without `parsed`) instead.
    """

    status: int
    url: str
    content_type: str
    text: str
    parsed: Any = field(default=_UNPARSED, compare=False, repr=False)

    def json(self) -> Any:
        """Decoded JSON body, parsed at most once (cached). None for an HTTP 204.

        The returned object is the shared cached value (every call returns the same one):
        treat it as read-only and copy it before mutating.
        """
        if self.parsed is _UNPARSED:
            object.__setattr__(self, "parsed", None if self.status == 204 else json.loads(self.text))
        return self.parsed


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with full jitter."""

    attempts: int = 6
    base_delay_s: float = 10.0
    max_delay_s: float = 300.0

    def delay(self, attempt: int) -> float:
        """Delay before retry number `attempt` (1-based)."""
        cap = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return random.uniform(cap / 2, cap)


RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def make_session() -> requests.Session:
    """HTTP session with a descriptive User-Agent."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def get_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    *,
    timeout_s: float = 60.0,
    policy: RetryPolicy = RetryPolicy(),
    ok_status: frozenset[int] = frozenset({200}),
    expect_json: bool = True,
) -> HttpResponse:
    """GET with timeout and retry/backoff on network errors, 429/5xx and bad 2xx bodies.

    Statuses in `ok_status` are returned to the caller; other 4xx raise HttpError immediately.
    With `expect_json`, a 2xx whose body is not valid JSON (HTML WAF block page, truncated or
    corrupted JSON) is treated as transient and retried. A non-2xx status in `ok_status` (e.g.
    404) with a non-JSON body is not the API talking (it is a CDN/routing error page): it is
    deterministic, so it raises HttpError at once instead of burning the whole retry budget.
    An HTTP 204 in `ok_status` has no body by definition: it is returned at once (no JSON
    check, no retry) and its `.json()` is None.
    When every attempt fails transiently it raises RetriesExhausted (a RuntimeError).
    """
    last_error = "unknown error"
    for attempt in range(1, policy.attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout_s)
            full_url = redact_url(resp.url)
            ctype = resp.headers.get("Content-Type", "")
            if resp.status_code in ok_status:
                if resp.status_code == 204:
                    return HttpResponse(204, full_url, ctype, resp.text, parsed=None)
                if not expect_json:
                    return HttpResponse(resp.status_code, full_url, ctype, resp.text)
                body, problem = _parse_json_body(ctype, resp.text)
                if problem is None:
                    return HttpResponse(resp.status_code, full_url, ctype, resp.text, parsed=body)
                if not 200 <= resp.status_code < 300:
                    raise HttpError(resp.status_code, resp.url, f"{problem}: {resp.text}")
                last_error = problem
            elif resp.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {resp.status_code}"
            else:
                raise HttpError(resp.status_code, resp.url, resp.text)
        except requests.RequestException as exc:  # timeouts, connection resets
            # Only the exception class is logged: its message may embed the full URL.
            last_error = type(exc).__name__
        if attempt < policy.attempts:
            wait = policy.delay(attempt)
            logger.warning(
                "GET %s failed (%s), attempt %d/%d, retrying in %.1fs",
                redact_url(url), last_error, attempt, policy.attempts, wait,
            )
            time.sleep(wait)
    raise RetriesExhausted(url, policy.attempts, last_error)


def _parse_json_body(content_type: str, text: str) -> tuple[Any, str | None]:
    """(decoded body, None) if the body is usable JSON, else (None, why it is not)."""
    if "json" not in content_type.lower():
        return None, f"unexpected content-type {content_type!r} (likely WAF/rate-limit page)"
    try:
        return json.loads(text), None
    except ValueError as exc:  # JSONDecodeError subclasses ValueError
        return None, f"invalid JSON body ({type(exc).__name__} at char {getattr(exc, 'pos', '?')}; likely truncated)"


def write_immutable_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically; refuse to overwrite an existing bronze file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"bronze file already exists (immutable): {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def connect_db(db_path: Path = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) the project DuckDB database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))
