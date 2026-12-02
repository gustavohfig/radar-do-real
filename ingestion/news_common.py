"""Shared model for the news bronze layer (Google News RSS and GDELT DOC 2.0).

Tables (schema `bronze`):

* `news`: one row per article per source. Key `news_id` = sha256 (first 32 hex chars) of
  `source` + normalized URL (see `normalize_url`). Google News only exposes an opaque
  redirector link (`news.google.com/rss/articles/<id>`), never the publisher URL, so an
  article seen by both sources gets two rows (one per source); cross-source dedupe is a
  silver job (normalized title + day). Within a source, the same article returned by several
  queries is stored ONCE.
* `news_query_hit`: the article x query relation (which query/topic found which article).
  Key `(news_id, query_id)`. Insert-only in practice: the change column is constant, so the
  first `source_file`/`loaded_at` (first time the query saw the article) never move.
* `news_fetch_log`: append-only log of every request (source, query, window, item count,
  truncated flag, bronze file). It is what tells "no news that day" apart from "never
  fetched", drives the resumable GDELT backfill and documents truncation (result caps).

Timestamps: `published_at_utc` is always naive UTC (converted explicitly); the original
string goes to `published_raw`. `published_precision` says how far the instant can be trusted
('datetime', or 'date' when the source only knows the day, see the source modules).
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import duckdb
import pandas as pd

from ingestion.bronze_upsert import UpsertCounts, run_in_transaction, stamp_frame, upsert_rows
from ingestion.common import connect_db

logger = logging.getLogger("ingestion.news_common")

NEWS_TABLE = "bronze.news"
HIT_TABLE = "bronze.news_query_hit"
LOG_TABLE = "bronze.news_fetch_log"

NEWS_KEY = ["news_id"]
HIT_KEY = ["news_id", "query_id"]
LOG_KEY = ["source", "query_id", "window_start_utc", "window_end_utc", "fetched_at_utc"]

NEWS_COLUMNS = [
    "news_id", "source", "url", "url_normalized", "title", "description", "publisher",
    "publisher_url", "domain", "language", "source_country", "published_at_utc",
    "published_raw", "published_precision", "loaded_by_query_id", "record_raw",
    "source_file", "loaded_at",
]
HIT_COLUMNS = HIT_KEY + ["source", "hit_raw", "source_file", "loaded_at"]
LOG_COLUMNS = LOG_KEY + ["query_text", "http_status", "item_count", "truncated", "source_file"]

DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {NEWS_TABLE} (
    news_id             VARCHAR   NOT NULL PRIMARY KEY,  -- sha256(source|url_normalized)[:32]
    source              VARCHAR   NOT NULL,              -- 'google_news' | 'gdelt'
    url                 VARCHAR   NOT NULL,              -- as sent by the source
    url_normalized      VARCHAR   NOT NULL,              -- hashed into news_id
    title               VARCHAR   NOT NULL,
    description         VARCHAR,                         -- plain text; Google: title + publisher, GDELT: NULL
    publisher           VARCHAR,                         -- Google <source> text
    publisher_url       VARCHAR,                         -- Google <source url>
    domain              VARCHAR,                         -- publisher host (GDELT domain / Google source url host)
    language            VARCHAR,                         -- GDELT language / Google feed hl
    source_country      VARCHAR,                         -- GDELT sourcecountry / Google feed gl
    published_at_utc    TIMESTAMP NOT NULL,              -- naive UTC (Google pubDate, GDELT seendate)
    published_raw       VARCHAR   NOT NULL,              -- original timestamp string
    published_precision VARCHAR   NOT NULL,              -- 'datetime' | 'date'
    loaded_by_query_id  VARCHAR   NOT NULL,              -- query that inserted (or last changed) the row
    record_raw          VARCHAR   NOT NULL,              -- canonical JSON of the source item (change detection)
    source_file         VARCHAR   NOT NULL,
    loaded_at           TIMESTAMP NOT NULL               -- UTC; last insert or change of record_raw
);
CREATE TABLE IF NOT EXISTS {HIT_TABLE} (
    news_id     VARCHAR   NOT NULL,
    query_id    VARCHAR   NOT NULL,
    source      VARCHAR   NOT NULL,
    hit_raw     VARCHAR   NOT NULL,  -- constant (= query_id): rows are never updated
    source_file VARCHAR   NOT NULL,  -- first bronze file where the query returned the article
    loaded_at   TIMESTAMP NOT NULL,  -- UTC; first time the query returned the article
    PRIMARY KEY (news_id, query_id)
);
CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
    source           VARCHAR   NOT NULL,
    query_id         VARCHAR   NOT NULL,
    window_start_utc TIMESTAMP NOT NULL,  -- naive UTC; Google 'recent' feeds: fetched_at - when
    window_end_utc   TIMESTAMP NOT NULL,
    fetched_at_utc   TIMESTAMP NOT NULL,
    query_text       VARCHAR   NOT NULL,
    http_status      INTEGER   NOT NULL,
    item_count       INTEGER   NOT NULL,  -- items returned by the source (before dedupe)
    truncated        BOOLEAN   NOT NULL,  -- item_count hit the source cap: the window is incomplete
    source_file      VARCHAR   NOT NULL,
    PRIMARY KEY (source, query_id, window_start_utc, window_end_utc, fetched_at_utc)
);
"""

# Query parameters that only track the click, never identify the article.
_TRACKING_PARAMS = re.compile(r"^(utm_.*|oc|fbclid|gclid|mc_cid|mc_eid|ref|cmpid|amp)$", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

LOCK_RETRIES = 20
LOCK_WAIT_S = 15.0


def normalize_url(url: str) -> str:
    """Stable form of an article URL for hashing.

    https scheme, lowercase host without 'www.', no fragment, no tracking parameters (utm_*,
    oc, fbclid, ...), remaining parameters sorted, no trailing slash.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError(f"URL without host: {url[:200]!r}")
    if host.startswith("www."):
        host = host[4:]
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    query = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                   if not _TRACKING_PARAMS.match(k))
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, urlencode(query), ""))


def make_news_id(source: str, url_normalized: str) -> str:
    """Natural key of an article within a source (128-bit hex)."""
    return hashlib.sha256(f"{source}|{url_normalized}".encode("utf-8")).hexdigest()[:32]


def canonical_json(obj: Any) -> str:
    """Deterministic JSON (sorted keys, no spaces) used as change-detection payload."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def html_to_text(fragment: str | None) -> str | None:
    """Strip tags and entities from an HTML fragment; None/blank -> None."""
    if not fragment:
        return None
    text = _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", fragment))).strip()
    return text or None


def naive_utc(ts: datetime) -> datetime:
    """Aware datetime -> naive UTC (refuses naive input: the zone must be explicit)."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"timestamp {ts!r} has no timezone")
    return ts.astimezone(timezone.utc).replace(tzinfo=None)


def ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/tables if missing."""
    con.execute(DDL)


@contextmanager
def open_db(db_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Short-lived connection; waits and retries while another process holds the file lock."""
    for attempt in range(1, LOCK_RETRIES + 1):
        try:
            con = connect_db(db_path)
            break
        except duckdb.IOException as exc:
            if not _is_lock_error(exc) or attempt == LOCK_RETRIES:
                raise
            logger.warning("DuckDB is locked by another process, retry %d/%d in %.0fs",
                           attempt, LOCK_RETRIES, LOCK_WAIT_S)
            time.sleep(LOCK_WAIT_S)
    try:
        yield con
    finally:
        con.close()


# Exact DuckDB messages for "file held by another process" (a bare 'lock' substring would also
# match e.g. 'invalid block checksum' and retry a corrupt file for 5 minutes).
_LOCK_MESSAGES = (
    "could not set lock on file",   # Linux/macOS
    "file is already open in",      # Windows: '... being used by another process. File is already open in <exe> (PID n)'
)


def _is_lock_error(exc: duckdb.IOException) -> bool:
    """True only for DuckDB's 'database file held by another process' errors."""
    msg = str(exc).lower()
    return any(m in msg for m in _LOCK_MESSAGES)


class BadUrlError(ValueError):
    """An item whose URL cannot be normalized (empty host, malformed port): it is skipped."""


# Per-item validation: one malformed item (empty/missing title or URL, bad date, not an object) is skipped
# with a WARNING instead of failing the window. Otherwise the same item fails the same window on every run
# and the query is stuck for good (GDELT backfill, dec/2026: one article with title '' blocked gd_br_mercado).
# Strictness stays where it protects integrity: a body that is not the expected document fails the window
# (parse_body / parse_items), and so does a window where most items are malformed (a format change, not
# one bad record): more than MAX_BAD_ITEM_SHARE of the items, with at least MIN_ITEMS_FOR_BAD_SHARE items.
MAX_BAD_ITEM_SHARE = 0.5
MIN_ITEMS_FOR_BAD_SHARE = 5
ITEM_ERRORS = (KeyError, ValueError, TypeError, AttributeError)


def check_bad_item_share(n_items: int, n_bad: int, what: str) -> None:
    """Raise ValueError when malformed items look like a format change rather than a few bad records."""
    if n_items >= MIN_ITEMS_FOR_BAD_SHARE and n_bad > MAX_BAD_ITEM_SHARE * n_items:
        raise ValueError(f"{what}: {n_bad} of {n_items} items malformed (> {MAX_BAD_ITEM_SHARE:.0%}); "
                         "the response format probably changed")


class QueryFailures(RuntimeError):
    """Some queries failed while the others were committed.

    `failures` maps query -> error for every query that stopped early; `throttled` is the
    subset that stopped only because the API kept throttling (429/5xx/timeouts): transient,
    the next incremental run re-reads it, so callers do not turn it into exit code 1.
    `results` carries what the run committed before raising (e.g. WindowStats), so a CLI can
    still print its summary.
    """

    def __init__(self, failures: dict[str, str], throttled: frozenset[str] | set[str] = frozenset(),
                 results: list[Any] | None = None) -> None:
        super().__init__(f"{len(failures)} query(ies) failed: {failures}")
        self.failures = failures
        self.throttled = frozenset(throttled)
        self.results: list[Any] = list(results or [])

    @property
    def real(self) -> dict[str, str]:
        """Failures that are not throttling (bad query, bad payload, database error)."""
        return {k: v for k, v in self.failures.items() if k not in self.throttled}


class Deadline:
    """Wall-clock budget shared by every request of a run (None = unlimited)."""

    def __init__(self, minutes: float | None) -> None:
        self.at = None if minutes is None else time.monotonic() + minutes * 60

    def remaining(self) -> float:
        """Seconds left (inf when unlimited, never negative)."""
        return float("inf") if self.at is None else max(0.0, self.at - time.monotonic())

    def expired(self) -> bool:
        return self.at is not None and time.monotonic() >= self.at


ConnFactory = Callable[[], AbstractContextManager[duckdb.DuckDBPyConnection]]


def conn_factory(con_or_path: duckdb.DuckDBPyConnection | Path) -> ConnFactory:
    """An open connection is reused as is (run_all); a path opens one short connection per call."""
    if isinstance(con_or_path, duckdb.DuckDBPyConnection):
        return lambda: nullcontext(con_or_path)
    return lambda: open_db(con_or_path)


def dedupe_last(frame: pd.DataFrame, key_cols: list[str]) -> tuple[pd.DataFrame, int]:
    """Drop repeated keys (last wins) and return (frame, number of rows dropped)."""
    before = len(frame)
    frame = frame.drop_duplicates(key_cols, keep="last").reset_index(drop=True)
    return frame, before - len(frame)


def load_batch(
    con: duckdb.DuckDBPyConnection,
    news_rows: list[dict[str, Any]],
    hit_rows: list[dict[str, Any]],
    log_rows: list[dict[str, Any]],
    path: Path,
    run_ts: datetime,
) -> tuple[UpsertCounts, UpsertCounts, int]:
    """Upsert articles + hits and append the fetch log of one bronze file, in ONE transaction.

    Returns (news counts, hit counts, news rows dropped by in-batch dedupe). Rows must not
    carry source_file/loaded_at (they are stamped here).
    """
    news = pd.DataFrame(news_rows, columns=[c for c in NEWS_COLUMNS if c not in ("source_file", "loaded_at")])
    news, dropped = dedupe_last(news, NEWS_KEY)  # keep="last": the upsert refuses repeated keys
    news = stamp_frame(news, path, run_ts)[NEWS_COLUMNS]
    hits = pd.DataFrame(hit_rows, columns=["news_id", "query_id", "source", "hit_raw"])
    hits, _ = dedupe_last(hits, HIT_KEY)
    hits = stamp_frame(hits, path, run_ts)[HIT_COLUMNS]
    log = pd.DataFrame(log_rows, columns=[c for c in LOG_COLUMNS if c != "source_file"])
    log, _ = dedupe_last(log, LOG_KEY)
    log = stamp_frame(log, path, run_ts).drop(columns="loaded_at")[LOG_COLUMNS]

    def _work() -> tuple[UpsertCounts, UpsertCounts]:
        n = upsert_rows(con, NEWS_TABLE, news, NEWS_KEY, "record_raw")
        h = upsert_rows(con, HIT_TABLE, hits, HIT_KEY, "hit_raw")
        upsert_rows(con, LOG_TABLE, log, LOG_KEY, "source_file")
        return n, h

    n_counts, h_counts = run_in_transaction(con, _work)
    return n_counts, h_counts, dropped
