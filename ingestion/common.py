"""Shared helpers for ingestion modules: paths, logging, HTTP with retry, DuckDB."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import duckdb
import requests

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
BRONZE_DIR: Path = DATA_DIR / "bronze"
DEFAULT_DB_PATH: Path = DATA_DIR / "radar.duckdb"

USER_AGENT = "radar-do-real/0.1 (+https://github.com/gustavohfig/radar-do-real)"

# Query-string parameters that must never be logged or persisted.
_SECRET_PARAMS = {"api_key", "apikey", "key", "token", "access_token"}

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class HttpResponse:
    """Minimal response snapshot kept for bronze persistence."""

    status: int
    url: str
    content_type: str
    text: str

    def json(self) -> Any:
        return json.loads(self.text)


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
    """GET with timeout and retry/backoff on network errors, 429/5xx and non-JSON bodies.

    Statuses in `ok_status` are returned to the caller; other 4xx raise HttpError immediately.
    A 200 with an HTML body (e.g. a WAF block page) is treated as retryable when
    `expect_json` is set.
    """
    last_error = "unknown error"
    for attempt in range(1, policy.attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout_s)
            full_url = redact_url(resp.url)
            ctype = resp.headers.get("Content-Type", "")
            if resp.status_code in ok_status:
                if not expect_json or "json" in ctype.lower():
                    return HttpResponse(resp.status_code, full_url, ctype, resp.text)
                last_error = f"unexpected content-type {ctype!r} (likely WAF/rate-limit page)"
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
    raise RuntimeError(f"GET {redact_url(url)} failed after {policy.attempts} attempts: {last_error}")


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
