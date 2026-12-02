"""GDELT DOC 2.0 API -> bronze JSON + DuckDB (bronze.news & co., bronze.news_gdelt_timeline).

What was verified on the API (nov/2026, no key):

* Endpoint: GET https://api.gdeltproject.org/api/v2/doc/doc?query=..&mode=artlist&format=json
  &maxrecords=250&sort=datedesc&startdatetime=YYYYMMDDHHMMSS&enddatetime=YYYYMMDDHHMMSS (UTC).
  Full-text index from 2017-01-01; without start/end it searches only the last 3 months.
* **Rate limit**: the documented rule is 1 request / 5 s, but in practice the API is
  saturated: ~70-80% of the requests got **HTTP 429** (plain text "Please limit requests to
  one every 5 seconds..."), even with 30 s between requests and after 90 s idle. Responses
  take 10-35 s (429s included), and one connection timed out. Realistic throughput is ~1
  successful request per 1-4 min.
* **Retry and time budget** (one level only): `_get` calls `common.get_with_retry` for a
  single attempt and owns the loop: up to POLICY.attempts (8) HTTP calls per request for
  429/5xx/network errors and the 'please limit' text (also with HTTP 200), 15-60 s apart,
  >= 6 s between request starts. A `Deadline` covers the WHOLE call (timelines,
  incremental, backfill and every retry wait; the request timeout is capped by it):
  `--max-minutes` (default 20) on the CLI, `time_budget()` in run_all. When timelines and
  articles share a budget of at least MIN_SPLIT_MINUTES, the timelines may use only
  (1 - ARTICLES_RESERVE_SHARE) of it, so the article lists always get their part. Outcomes:
  - budget spent (DeadlineReached): the call returns what it committed, warning only;
  - retries exhausted (Throttled): that query stops, listed in QueryFailures.throttled,
    warning only (exit 0); the next run re-reads it from the fetch log;
  - real errors (query refused, broken payload, DuckDB): QueryFailures.real -> exit 1.
* **Formats**: artlist -> {"articles": [{url, url_mobile, title, seendate, socialimage,
  domain, language, sourcecountry}]}. **No match = `{}`** (2 bytes, no "articles" key). A bad
  query comes back as plain text (deterministic: GdeltQueryError, no retry). The body is
  parsed with json.loads(strict=False) (control characters inside titles) and is stored as
  text in bronze. No snippet/description and **no tone in artlist**: text for the LLM is the
  title only (titles come tokenized: 'Ir� x Israel : veja como...', spaces before
  punctuation; the silver can tidy them).
* `seendate` ('20241001T220000Z') is when GDELT crawled the article (UTC, 15-minute grid),
  not the publication time. It goes to published_at_utc (precision 'datetime') with the
  original in published_raw. Fine for daily features: crawl is usually minutes-hours later.
* **Accents break queries**: 'dólar' (also quoted) matched English pages about tacos;
  'dolar' alone matches Spanish forex pages; '(dólar OR câmbio) sourcelang:portuguese'
  returned `{}`. So queries use accent-free, Brazil-specific terms (copom, selic, ibovespa,
  "banco central", haddad...) plus `sourcecountry:brazil` / `sourcelang:english`.
* Full-text matching is loose: 'copom' also returned unrelated local news (the term is
  somewhere on the page). Relevance is left to the LLM (Phase 6) / a silver title filter.
* **Coverage of Brazilian media is thin and fell over time**: 'copom sourcecountry:brazil'
  hit the 250 cap in 3 days in jan/2017, but 'copom' had only ~10 articles/day in oct/2024
  (out of ~175k articles/day indexed). The `truncated` flag in news_fetch_log marks windows
  that hit 250 (the window is then incomplete, sorted newest first).
* **Timelines**: mode=timelinetone (average tone) and mode=timelinevolraw (article count
  + `norm` = all articles indexed that day) return ONE point per UTC day, and a single
  request covers 2017-01-01..today (3570 points). That is a cheap daily feature with full
  history, so it is stored in bronze.news_gdelt_timeline (the last 7 days are re-read,
  because the current day is partial). Tone is GDELT's dictionary tone, not about the BRL.
* Duplicates: the same story comes from several URLs (syndication, http vs https, AMP):
  url normalization merges scheme/www/tracking params; syndicated copies stay separate rows
  (same title, different domain) for the silver to collapse.

Usage:
    python -m ingestion.news_gdelt                                   # incremental
    python -m ingestion.news_gdelt --backfill-since 2024-01-01 --max-minutes 20
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb
import requests

import pandas as pd

from ingestion.bronze_upsert import UpsertCounts, stamp_frame, upsert_frame
from ingestion.common import (
    BRONZE_DIR,
    DEFAULT_DB_PATH,
    HttpResponse,
    RetriesExhausted,
    RetryPolicy,
    get_with_retry,
    make_session,
    setup_logging,
    write_immutable_json,
)
from ingestion.news_common import (
    ITEM_ERRORS,
    LOG_TABLE,
    BadUrlError,
    ConnFactory,
    Deadline,
    QueryFailures,
    canonical_json,
    check_bad_item_share,
    conn_factory,
    ensure_tables,
    load_batch,
    make_news_id,
    naive_utc,
    normalize_url,
)

logger = logging.getLogger("ingestion.news_gdelt")

BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
SOURCE = "gdelt"
MAX_RECORDS = 250                      # API maximum per request
MIN_INTERVAL_S = 6.0                   # API asks for <= 1 request / 5 s (measured from request start)
DEFAULT_WINDOW_HOURS = 24
DEFAULT_BACKFILL_WINDOW_HOURS = 168  # one week per request: few requests per year of history
MIN_BACKFILL_WINDOW_HOURS = 6        # floor when a truncated backfill window is halved
DEFAULT_MAX_MINUTES = 20.0           # CLI / run_all budget for the whole GDELT run
# Share of the budget the timelines must leave to the article lists (they run first and can
# otherwise burn the whole budget on 429 retries). Only applied when the budget is at least
# MIN_SPLIT_MINUTES: one request may take a 90 s timeout plus retries, so a split of a tiny
# budget would starve both steps. Unused time of the timelines still goes to the articles.
ARTICLES_RESERVE_SHARE = 0.5
MIN_SPLIT_MINUTES = 6.0
REQUEST_TIMEOUT_S = 90.0
DEFAULT_LOOKBACK_HOURS = 24            # incremental re-reads the last day (GDELT indexes with delay)
DEFAULT_INITIAL_DAYS = 7
HISTORY_FLOOR = date(2017, 1, 1)       # DOC 2.0 full-text index starts in Jan 2017
# 429s are random server-side throttling (they came even after 90 s idle), not a penalty that grows
# with traffic, so short flat-ish retries recover faster than a long exponential backoff.
POLICY = RetryPolicy(attempts=8, base_delay_s=15.0, max_delay_s=60.0)  # single retry level (_get)


@dataclass(frozen=True)
class GdeltQuery:
    """One query: stable id, GDELT query text (with filters), theme."""

    query_id: str
    text: str
    theme: str


# Accent-free terms only: GDELT mangles accented query terms ('dólar' matched English pages
# about tacos), and 'dolar' alone matches Spanish forex pages, so the PT query relies on
# unambiguous Brazilian terms plus sourcecountry:brazil.
QUERIES: dict[str, GdeltQuery] = {q.query_id: q for q in [
    GdeltQuery("gd_br_mercado",
               '(copom OR selic OR ibovespa OR "banco central" OR "real brasileiro" OR haddad OR "risco fiscal") '
               "sourcecountry:brazil", "fx_monetary_br"),
    GdeltQuery("gd_en_brazil",
               '("brazilian real" OR "brazil central bank" OR "brazilian economy") '
               "sourcelang:english", "fx"),
]}

# Daily tone / volume timelines (one request returns one value per day for the whole span).
TIMELINE_QUERIES: dict[str, GdeltQuery] = {q.query_id: q for q in [
    *QUERIES.values(),
    GdeltQuery("gd_en_fed", '("federal reserve" OR "fed chair" OR "rate hike" OR "rate cut") sourcelang:english', "fed_us"),
    GdeltQuery("gd_en_dollar", '("dollar index" OR "us dollar" OR "emerging market currencies") sourcelang:english', "fx_global"),
]}
TIMELINE_MODES = ("timelinetone", "timelinevolraw")
TIMELINE_TABLE = "bronze.news_gdelt_timeline"
TIMELINE_KEY = ["query_id", "mode", "series", "date"]
TIMELINE_COLUMNS = TIMELINE_KEY + ["value", "norm", "record_raw", "source_file", "loaded_at"]
TIMELINE_DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {TIMELINE_TABLE} (
    query_id    VARCHAR   NOT NULL,
    mode        VARCHAR   NOT NULL,  -- timelinetone | timelinevolraw
    series      VARCHAR   NOT NULL,  -- 'Average Tone' | 'Article Count'
    date        DATE      NOT NULL,  -- UTC day of the bucket
    value       DOUBLE    NOT NULL,  -- average tone (-100..100) or matching article count
    norm        BIGINT,              -- volraw only: all articles GDELT indexed that day
    record_raw  VARCHAR   NOT NULL,
    source_file VARCHAR   NOT NULL,
    loaded_at   TIMESTAMP NOT NULL,
    PRIMARY KEY (query_id, mode, series, date)
);
"""
TIMELINE_LOOKBACK_DAYS = 7  # the current/last days are partial and get recomputed


@dataclass(frozen=True)
class WindowStats:
    """One request outcome. `covered_start` is the oldest instant really covered: it equals
    window_start unless the window hit the 250 cap (only the newest 250 came back)."""

    query_id: str
    window_start: datetime
    window_end: datetime
    items: int
    truncated: bool
    news: UpsertCounts
    hits: UpsertCounts
    covered_start: datetime | None = None
    skipped: int = 0


class GdeltQueryError(ValueError):
    """GDELT answered with a plain-text error about the query (deterministic, no retry)."""


class Throttled(RuntimeError):
    """GDELT kept throttling one request (429/5xx/timeouts/'please limit' text): transient."""


class DeadlineReached(Throttled):
    """The run's time budget ran out: stop cleanly, the next run resumes from the fetch log."""


# Budget shared by run_timelines() and run() when the caller passes none (run_all sets it).
_ACTIVE_DEADLINE: ContextVar[Deadline | None] = ContextVar("gdelt_deadline", default=None)


@contextmanager
def time_budget(minutes: float | None) -> Iterator[Deadline]:
    """Share one wall-clock budget across every GDELT call made inside the block."""
    deadline = Deadline(minutes)
    token = _ACTIVE_DEADLINE.set(deadline)
    try:
        yield deadline
    finally:
        _ACTIVE_DEADLINE.reset(token)


def active_budget() -> Deadline | None:
    """The budget opened by an enclosing time_budget() block, if any."""
    return _ACTIVE_DEADLINE.get()


def _resolve_deadline(deadline: Deadline | None, max_minutes: float | None) -> Deadline:
    """Explicit deadline > max_minutes > active time_budget() > unlimited."""
    if deadline is not None:
        return deadline
    if max_minutes is not None:
        return Deadline(max_minutes)
    return _ACTIVE_DEADLINE.get() or Deadline(None)


class _Throttle:
    """Keeps at least MIN_INTERVAL_S between request starts."""

    def __init__(self, interval_s: float = MIN_INTERVAL_S) -> None:
        self.interval_s = interval_s
        self._last = 0.0

    def wait(self, deadline: Deadline | None = None) -> None:
        delay = self._last + self.interval_s - time.monotonic()
        if deadline is not None:
            delay = min(delay, deadline.remaining())
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def fmt_gdelt(ts: datetime) -> str:
    """Naive UTC -> GDELT YYYYMMDDHHMMSS."""
    return ts.strftime("%Y%m%d%H%M%S")


# get_with_retry is called for ONE attempt: the only retry loop is _get (no nesting), so the
# worst case per request is POLICY.attempts HTTP calls, and every wait checks the deadline.
_ONE_SHOT = RetryPolicy(attempts=1, base_delay_s=0.0, max_delay_s=0.0)


def _get(session: requests.Session, throttle: _Throttle, params: dict[str, str], what: str,
         deadline: Deadline | None = None) -> HttpResponse:
    """Throttled GET with a single retry level and a deadline.

    Retries HTTP 429/5xx, network errors and the 'please limit' text (even with HTTP 200) up
    to POLICY.attempts times in total. Raises Throttled when they are exhausted,
    DeadlineReached when the budget would be exceeded, and HttpError at once for other 4xx.
    """
    deadline = deadline or Deadline(None)
    last = "unknown error"
    for attempt in range(1, POLICY.attempts + 1):
        if deadline.expired():
            raise DeadlineReached(f"time budget spent before {what}")
        throttle.wait(deadline)
        try:
            resp = get_with_retry(session, BASE_URL, params, policy=_ONE_SHOT, expect_json=False,
                                  timeout_s=min(REQUEST_TIMEOUT_S, max(5.0, deadline.remaining())))
        except RetriesExhausted as exc:  # 429/5xx/network error on the single attempt
            last = exc.last_error
        else:
            if not _is_rate_limit_text(resp.text):
                return resp
            last = f"rate-limit text with HTTP {resp.status}"
        if attempt < POLICY.attempts:
            wait = POLICY.delay(attempt)
            if wait >= deadline.remaining():
                raise DeadlineReached(f"time budget spent while retrying {what} ({last})")
            logger.warning("GDELT %s: %s, attempt %d/%d, retrying in %.0fs",
                           what, last, attempt, POLICY.attempts, wait)
            time.sleep(wait)
    raise Throttled(f"GDELT kept rate-limiting {what}: failed after {POLICY.attempts} attempts ({last})")


def fetch(session: requests.Session, throttle: _Throttle, query: GdeltQuery,
          start: datetime, end: datetime, deadline: Deadline | None = None) -> HttpResponse:
    """GET one artlist window."""
    params = {
        "query": query.text, "mode": "artlist", "format": "json", "maxrecords": str(MAX_RECORDS),
        "sort": "datedesc", "startdatetime": fmt_gdelt(start), "enddatetime": fmt_gdelt(end),
    }
    return _get(session, throttle, params, f"{query.query_id} {start}..{end}", deadline)


def _is_rate_limit_text(text: str) -> bool:
    """GDELT's throttling message ('Please limit requests to one every 5 seconds ...')."""
    return text.lstrip().lower().startswith("please limit requests")


def parse_body(text: str) -> list[dict[str, Any]]:
    """Articles of an artlist body. '{}' / '' = no match; plain text = query error."""
    body = text.strip()
    if not body or body == "{}":
        return []
    if not body.startswith("{"):
        raise GdeltQueryError(f"GDELT refused the query: {body[:300]}")
    parsed = json.loads(body, strict=False)  # GDELT titles may carry raw control chars
    arts = parsed.get("articles", [])
    if not isinstance(arts, list):
        raise ValueError(f"unexpected GDELT payload: {body[:200]}")
    return arts


def parse_seendate(raw: str) -> datetime:
    """'20241001T220000Z' (UTC) -> naive UTC."""
    return naive_utc(datetime.strptime(raw, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc))


def build_row(art: dict[str, Any], query: GdeltQuery) -> dict[str, Any]:
    """Typed bronze.news row for one GDELT article (BadUrlError if the URL is unusable; ValueError,
    KeyError or TypeError if the article is malformed)."""
    if not isinstance(art, dict):
        raise TypeError(f"article is a {type(art).__name__}, not an object")
    url, title, seen = art["url"], (art.get("title") or "").strip(), art["seendate"]
    if not isinstance(url, str) or not url.strip() or not title:
        raise ValueError("article without url/title")
    try:
        url_norm = normalize_url(url)
    except ValueError as exc:
        raise BadUrlError(str(exc)) from exc
    return {
        "news_id": make_news_id(SOURCE, url_norm),
        "source": SOURCE,
        "url": url,
        "url_normalized": url_norm,
        "title": title,
        "description": None,
        "publisher": None,
        "publisher_url": None,
        "domain": art.get("domain") or None,
        "language": art.get("language") or None,
        "source_country": art.get("sourcecountry") or None,
        "published_at_utc": parse_seendate(seen),
        "published_raw": seen,
        "published_precision": "datetime",
        "loaded_by_query_id": query.query_id,
        "record_raw": canonical_json(art),
    }


def build_rows(arts: list[dict[str, Any]], query: GdeltQuery, start: datetime) -> list[dict[str, Any]]:
    """Rows for every usable article. An unusable URL or a malformed article (empty/missing url or title,
    bad seendate, not an object) is skipped with a WARNING (count = items - rows, WindowStats.skipped);
    the window fails only when most articles are malformed (news_common.check_bad_item_share)."""
    rows, malformed = [], 0
    for idx, art in enumerate(arts):
        try:
            rows.append(build_row(art, query))
        except BadUrlError as exc:
            logger.warning("%s %s article #%d skipped (bad URL): %s", query.query_id, start, idx, exc)
        except ITEM_ERRORS as exc:
            malformed += 1
            logger.warning("%s %s article #%d skipped (malformed: %s: %s): %s", query.query_id,
                           f"{start:%Y-%m-%d %H:%M}", idx, type(exc).__name__, exc, str(art)[:200])
    check_bad_item_share(len(arts), malformed, f"{query.query_id} {start:%Y-%m-%d %H:%M}")
    return rows


def bronze_path(query_id: str, start: datetime, end: datetime, run_ts: datetime) -> Path:
    """Immutable bronze file for one request."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    return (BRONZE_DIR / "news_gdelt" / f"query={query_id}"
            / f"{stamp}_{start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}.json")


def persist_bronze(query: GdeltQuery, start: datetime, end: datetime, run_ts: datetime,
                   resp: HttpResponse, n_items: int | None, parse_error: str | None = None) -> Path:
    """Write the raw body (kept as text: GDELT JSON is not always strict) plus metadata.

    Called BEFORE a parse problem is raised, so an unexpected answer (error text, broken JSON)
    is kept for diagnosis; then n_items is None and parse_error says why."""
    path = bronze_path(query.query_id, start, end, run_ts)
    write_immutable_json(path, {
        "metadata": {
            "source": SOURCE,
            "query_id": query.query_id,
            "query_text": query.text,
            "theme": query.theme,
            "window_start_utc": start.isoformat(),
            "window_end_utc": end.isoformat(),
            "ingested_at_utc": run_ts.isoformat(),
            "url": resp.url,
            "http_status": resp.status,
            "content_type": resp.content_type,
            "record_count": n_items,
            "truncated": n_items is not None and n_items >= MAX_RECORDS,
            "parse_error": parse_error,
        },
        "response": {"format": "json-text", "body": resp.text},
    })
    return path


def covered_start(arts: list[dict[str, Any]], start: datetime) -> datetime:
    """Oldest instant really covered: on a truncated window, the oldest seendate returned."""
    if len(arts) < MAX_RECORDS:
        return start
    seen = []
    for a in arts:  # malformed articles are skipped by build_rows: ignore their seendate here too
        try:
            seen.append(parse_seendate(a["seendate"]))
        except ITEM_ERRORS:
            continue
    return max(start, min(seen)) if seen else start


def ingest_window(connect: ConnFactory, session: requests.Session, throttle: _Throttle,
                  query: GdeltQuery, start: datetime, end: datetime,
                  deadline: Deadline | None = None) -> WindowStats:
    """Fetch, persist (always first) and load one query window.

    The fetch log stores the window as COVERED: when the 250 cap is hit, window_start_utc is
    the oldest seendate returned, so the backfill (which resumes from min(window_start_utc))
    re-requests the uncovered older part instead of skipping it."""
    run_ts = datetime.now(timezone.utc)
    resp = fetch(session, throttle, query, start, end, deadline)
    try:
        arts, error = parse_body(resp.text), None
    except ValueError as exc:  # GdeltQueryError, broken JSON
        arts, error = None, exc
    path = persist_bronze(query, start, end, run_ts, resp, None if arts is None else len(arts),
                          None if error is None else f"{type(error).__name__}: {error}")
    if error is not None:
        raise error
    rows = build_rows(arts, query, start)
    truncated = len(arts) >= MAX_RECORDS
    cov = covered_start(arts, start)
    hits = [{"news_id": r["news_id"], "query_id": query.query_id, "source": SOURCE,
             "hit_raw": query.query_id} for r in rows]
    log = [{"source": SOURCE, "query_id": query.query_id, "window_start_utc": cov,
            "window_end_utc": end, "fetched_at_utc": naive_utc(run_ts), "query_text": query.text,
            "http_status": resp.status, "item_count": len(arts), "truncated": truncated}]
    with connect() as con:
        news_c, hit_c, _ = load_batch(con, rows, hits, log, path, run_ts)
    stats = WindowStats(query.query_id, start, end, len(arts), truncated, news_c, hit_c, cov,
                        skipped=len(arts) - len(rows))
    logger.info("%s %s..%s: items=%d skipped=%d truncated=%s covered_from=%s news=%s hits=%s",
                query.query_id, start, end, len(arts), stats.skipped, truncated, cov, news_c, hit_c)
    return stats


def fetched_range(connect: ConnFactory, query_id: str) -> tuple[datetime | None, datetime | None]:
    """(min window_start, max window_end) already fetched for a query."""
    with connect() as con:
        ensure_tables(con)
        [(lo, hi)] = con.execute(
            f"SELECT min(window_start_utc), max(window_end_utc) FROM {LOG_TABLE} "
            "WHERE source = ? AND query_id = ?", [SOURCE, query_id]).fetchall()
    return lo, hi


def backfill_floor(backfill_since: date) -> datetime:
    """Oldest instant the backfill walks down to (never before the DOC 2.0 index start)."""
    return datetime.combine(max(backfill_since, HISTORY_FLOOR), datetime.min.time())


def backfill_status(con_or_path: duckdb.DuckDBPyConnection | Path, backfill_since: date,
                    query_ids: list[str] | None = None) -> dict[str, tuple[datetime | None, int, bool]]:
    """Per query: (oldest covered instant, holes left by truncated windows, done?).

    Done = the fetch log reaches `backfill_since` (floored at 2017-01-01) and has no truncated-window hole,
    i.e. a `--backfill-since` run would make no backfill request. Used by the backfill workflow to stop itself.
    """
    connect = conn_factory(con_or_path)
    floor = backfill_floor(backfill_since)
    out: dict[str, tuple[datetime | None, int, bool]] = {}
    for qid in query_ids or list(QUERIES):
        lo, _ = fetched_range(connect, qid)
        holes = len(fetch_gaps(connect, qid))
        out[qid] = (lo, holes, lo is not None and lo <= floor and holes == 0)
    return out


def floor_hours(ts: datetime, hours: int) -> datetime:
    """Floor a naive UTC timestamp to a multiple of `hours` since midnight."""
    ts = ts.replace(minute=0, second=0, microsecond=0)
    return ts.replace(hour=ts.hour - ts.hour % hours) if hours < 24 else ts.replace(hour=0)


def forward_windows(start: datetime, now: datetime, hours: int) -> list[tuple[datetime, datetime]]:
    """Consecutive windows from start up to now (the last one ends at now)."""
    out, cur = [], start
    while cur < now:
        nxt = min(cur + timedelta(hours=hours), now)
        out.append((cur, nxt))
        cur = nxt
    return out


class _Outcome:
    """Collects per-query failures; throttling is kept apart from real errors."""

    def __init__(self) -> None:
        self.failures: dict[str, str] = {}
        self.throttled: set[str] = set()
        self.stopped = False  # deadline reached: no more requests in this run

    def record(self, key: str, exc: BaseException, what: str) -> None:
        if isinstance(exc, DeadlineReached):
            logger.warning("GDELT time budget spent during %s; the next run resumes from the fetch log", what)
            self.stopped = True
        elif isinstance(exc, Throttled):
            logger.warning("GDELT %s stopped by throttling (transient, re-read next run): %s", what, exc)
            self.failures[key] = f"{type(exc).__name__}: {exc}"
            self.throttled.add(key)
        else:
            logger.exception("GDELT %s FAILED", what)
            self.failures[key] = f"{type(exc).__name__}: {exc}"

    def raise_if_any(self, results: list[Any] | None = None) -> None:
        if self.failures:
            raise QueryFailures(self.failures, self.throttled, results=results)


def run(con_or_path: duckdb.DuckDBPyConnection | Path, query_ids: list[str] | None = None,
        backfill_since: date | None = None, max_minutes: float | None = None,
        window_hours: int = DEFAULT_WINDOW_HOURS,
        lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
        backfill_window_hours: int = DEFAULT_BACKFILL_WINDOW_HOURS,
        deadline: Deadline | None = None) -> list[WindowStats]:
    """Incremental pass (newest data) for each query, then an optional backward backfill.

    Incremental: first the holes of the fetch log (`fetch_gaps`: the uncovered older part of a
    truncated window whose re-read was cut short), then from max fetched window_end - lookback
    (empty log: last DEFAULT_INITIAL_DAYS days) up to now. A window that hits the 250 cap is
    re-requested for its uncovered older part right away (`_ingest_covering`). Backfill:
    windows walking backward from the oldest covered window down to `backfill_since`. Each
    window is its own transaction, so an interrupted run resumes.

    The time budget (`deadline`, else `max_minutes`, else the active time_budget()) covers the
    whole call, retries included; when it runs out the call returns what it committed, with no
    error. A query that keeps failing stops while the others go on; QueryFailures is raised at
    the end (its `throttled` subset is transient, see QueryFailures.real) and carries the
    committed WindowStats in `.results`.
    """
    connect = conn_factory(con_or_path)
    session = make_session()
    throttle = _Throttle()
    deadline = _resolve_deadline(deadline, max_minutes)
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    results: list[WindowStats] = []
    qids = query_ids or list(QUERIES)
    out = _Outcome()
    for qid in qids:
        if out.stopped or deadline.expired():
            out.stopped = True
            break
        try:
            for g_start, g_end in fetch_gaps(connect, qid):
                logger.info("%s re-reading uncovered part %s..%s of a truncated window", qid, g_start, g_end)
                _ingest_covering(connect, session, throttle, QUERIES[qid], g_start, g_end, deadline, results)
            _, hi = fetched_range(connect, qid)
            start = (floor_hours(now - timedelta(days=DEFAULT_INITIAL_DAYS), window_hours) if hi is None
                     else floor_hours(hi - timedelta(hours=lookback_hours), window_hours))
            for w_start, w_end in forward_windows(start, now, window_hours):
                _ingest_covering(connect, session, throttle, QUERIES[qid], w_start, w_end, deadline, results)
        except Exception as exc:  # isolate the query; reported at the end
            out.record(qid, exc, f"{qid} incremental")
    if backfill_since is not None and not out.stopped:
        # a query only THROTTLED in the incremental still backfills (429s are random, the deadline bounds the
        # run); a query with a real error does not
        _backfill(connect, session, throttle, [q for q in qids if q not in out.failures or q in out.throttled],
                  backfill_since, deadline, backfill_window_hours, results, out)
    out.raise_if_any(results)
    return results


def fetch_gaps(connect: ConnFactory, query_id: str) -> list[tuple[datetime, datetime]]:
    """Holes left by truncated windows: (end of everything logged before, covered start of a
    truncated window), whenever the first is older than the second.

    Such a hole appears when a window hit the 250 cap (the log stores its COVERED start) and
    the re-read of the older part did not happen (deadline, throttling, a crash, or a run from
    before `_ingest_covering`). Holes before a non-truncated window are not this function's
    business (windows are contiguous by construction; the backfill walks below the oldest)."""
    with connect() as con:
        ensure_tables(con)
        rows = con.execute(f"""
            WITH w AS (
                SELECT window_start_utc AS s, truncated,
                       max(window_end_utc) OVER (ORDER BY window_start_utc, window_end_utc
                                                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
                FROM {LOG_TABLE} WHERE source = ? AND query_id = ?)
            SELECT prev_end, s FROM w WHERE prev_end < s AND truncated ORDER BY prev_end""", [SOURCE, query_id]).fetchall()
    return [(lo, hi) for lo, hi in rows]


def _ingest_covering(connect: ConnFactory, session: requests.Session, throttle: _Throttle, query: GdeltQuery,
                     start: datetime, end: datetime, deadline: Deadline | None,
                     results: list[WindowStats]) -> None:
    """Ingest [start, end] and, while a window hits the 250 cap, re-request its uncovered older
    part [start, oldest seendate] (same progress rule as the backfill). Every committed window
    is appended to `results` at once, so a failure midway keeps the summary; the part not
    re-read stays a hole in the fetch log and `fetch_gaps` picks it up next run."""
    cur_end = end
    while True:
        stats = ingest_window(connect, session, throttle, query, start, cur_end, deadline)
        results.append(stats)
        cov = stats.covered_start or start
        if not stats.truncated or cov <= start:
            return
        cur_end = cov if cov < cur_end else cur_end - timedelta(minutes=15)  # always make progress
        if cur_end <= start:
            return
        logger.info("%s window truncated: re-reading %s..%s", query.query_id, start, cur_end)


def _backfill(connect: ConnFactory, session: requests.Session, throttle: _Throttle, qids: list[str],
              backfill_since: date, deadline: Deadline, backfill_window_hours: int,
              results: list[WindowStats], out: _Outcome) -> None:
    """Backward windows, round-robin across queries, until the floor or the deadline.

    A truncated window (250 cap) moves the cursor only to the oldest article returned and
    halves that query's window (down to MIN_BACKFILL_WINDOW_HOURS), so nothing is skipped."""
    floor = backfill_floor(backfill_since)
    cursors: dict[str, datetime | None] = {}
    for qid in qids:
        try:
            cursors[qid] = fetched_range(connect, qid)[0]
        except Exception as exc:
            out.record(qid, exc, f"{qid} backfill")
    hours = {qid: backfill_window_hours for qid in cursors}
    while any(c is not None and c > floor for c in cursors.values()):
        for qid, lo in cursors.items():
            if lo is None or lo <= floor:
                continue
            if deadline.expired():
                logger.warning("GDELT backfill time budget spent; next run resumes from %s", cursors)
                out.stopped = True
                return
            w_start = max(lo - timedelta(hours=hours[qid]), floor)
            try:
                stats = ingest_window(connect, session, throttle, QUERIES[qid], w_start, lo, deadline)
            except Exception as exc:
                out.record(qid, exc, f"{qid} backfill at {lo}")
                if out.stopped:
                    return
                cursors[qid] = None  # stop this query for this run; it resumes there next run
                continue
            results.append(stats)
            if stats.truncated:
                hours[qid] = max(MIN_BACKFILL_WINDOW_HOURS, hours[qid] // 2)
                nxt = stats.covered_start or w_start
                cursors[qid] = nxt if nxt < lo else lo - timedelta(minutes=15)  # always make progress
                logger.info("%s backfill window truncated: cursor %s, window now %dh",
                            qid, cursors[qid], hours[qid])
            else:
                cursors[qid] = w_start


def parse_timeline(text: str, query_id: str, mode: str) -> list[dict[str, Any]]:
    """Timeline body -> rows (one per series per UTC day). '{}' = no data."""
    body = text.strip()
    if not body or body == "{}":
        return []
    if not body.startswith("{"):
        raise GdeltQueryError(f"GDELT refused the query: {body[:300]}")
    rows = []
    for serie in json.loads(body, strict=False).get("timeline", []):
        for point in serie["data"]:
            rows.append({
                "query_id": query_id, "mode": mode, "series": serie["series"],
                "date": parse_seendate(point["date"]).date(),
                "value": float(point["value"]),
                "norm": int(point["norm"]) if point.get("norm") is not None else None,
                "record_raw": canonical_json(point),
            })
    return rows


def ingest_timeline(connect: ConnFactory, session: requests.Session, throttle: _Throttle,
                    query: GdeltQuery, mode: str, start: date, end: date,
                    deadline: Deadline | None = None) -> tuple[int, UpsertCounts]:
    """One timeline request for [start, end] (UTC days) -> bronze JSON (written first) + upsert."""
    run_ts = datetime.now(timezone.utc)
    params = {"query": query.text, "mode": mode, "format": "json",
              "startdatetime": f"{start:%Y%m%d}000000", "enddatetime": f"{end:%Y%m%d}235959"}
    resp = _get(session, throttle, params, f"{query.query_id} {mode}", deadline)
    try:
        rows, error = parse_timeline(resp.text, query.query_id, mode), None
    except (ValueError, KeyError, TypeError) as exc:
        rows, error = None, exc
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    path = (BRONZE_DIR / "news_gdelt_timeline" / f"query={query.query_id}" / f"mode={mode}"
            / f"{stamp}_{start:%Y%m%d}_{end:%Y%m%d}.json")
    write_immutable_json(path, {
        "metadata": {"source": SOURCE, "query_id": query.query_id, "query_text": query.text,
                     "mode": mode, "window_start": start.isoformat(), "window_end": end.isoformat(),
                     "ingested_at_utc": run_ts.isoformat(), "url": resp.url,
                     "http_status": resp.status, "record_count": None if rows is None else len(rows),
                     "parse_error": None if error is None else f"{type(error).__name__}: {error}"},
        "response": {"format": "json-text", "body": resp.text},
    })
    if error is not None:
        raise error
    frame = pd.DataFrame(rows, columns=[c for c in TIMELINE_COLUMNS if c not in ("source_file", "loaded_at")])
    frame = frame[frame["date"] <= end].drop_duplicates(TIMELINE_KEY, keep="last")
    frame = stamp_frame(frame, path, run_ts)[TIMELINE_COLUMNS]
    with connect() as con:
        con.execute(TIMELINE_DDL)
        counts = upsert_frame(con, TIMELINE_TABLE, frame, TIMELINE_KEY, "record_raw")
    logger.info("%s %s %s..%s: points=%d %s", query.query_id, mode, start, end, len(rows), counts)
    return len(rows), counts


def run_timelines(con_or_path: duckdb.DuckDBPyConnection | Path, query_ids: list[str] | None = None,
                  since: date | None = None, chunk_days: int = 4000, max_minutes: float | None = None,
                  deadline: Deadline | None = None,
                  articles_reserve: float = ARTICLES_RESERVE_SHARE) -> list[tuple[str, str, int, UpsertCounts]]:
    """Daily tone/volume per query: from `since` (default: last loaded day - lookback, or
    2017-01-01) to today (UTC), in chunks of `chunk_days` (one request returned all 3570
    daily points from 2017-01-01 to 2026-11-27, so the default is a single chunk).

    Same budget and failure rules as run(): the deadline stops the call cleanly, a failing
    series does not stop the others, QueryFailures (with its throttled subset and the
    committed results) at the end. `articles_reserve` is the share of the budget left
    untouched for the article lists that run next (`timeline_deadline`); 0 = no articles."""
    connect = conn_factory(con_or_path)
    session, throttle = make_session(), _Throttle()
    deadline = timeline_deadline(_resolve_deadline(deadline, max_minutes), articles_reserve)
    today = datetime.now(timezone.utc).date()
    results: list[tuple[str, str, int, UpsertCounts]] = []
    out = _Outcome()
    for qid in query_ids or list(TIMELINE_QUERIES):
        for mode in TIMELINE_MODES:
            if out.stopped or deadline.expired():
                if not out.stopped:
                    logger.warning("GDELT time budget spent before timeline %s %s", qid, mode)
                out.stopped = True
                break
            try:
                start = since or _timeline_start(connect, qid, mode)
                while start <= today:
                    end = min(start + timedelta(days=chunk_days - 1), today)
                    n, counts = ingest_timeline(connect, session, throttle, TIMELINE_QUERIES[qid],
                                                mode, start, end, deadline)
                    results.append((qid, mode, n, counts))
                    start = end + timedelta(days=1)
            except Exception as exc:
                out.record(f"{qid}/{mode}", exc, f"timeline {qid} {mode}")
    out.raise_if_any(results)
    return results


def timeline_deadline(shared: Deadline, articles_reserve: float = ARTICLES_RESERVE_SHARE) -> Deadline:
    """The timelines' own deadline: `shared` minus a reserve for the article lists.

    The reserve is `articles_reserve` x the time left now, applied only when that time is at
    least MIN_SPLIT_MINUTES (see ARTICLES_RESERVE_SHARE); otherwise, or when unlimited, it is
    `shared` itself. The articles keep using `shared`, so time the timelines leave goes to them."""
    left = shared.remaining()
    if articles_reserve <= 0 or left == float("inf") or left < MIN_SPLIT_MINUTES * 60:
        return shared
    return Deadline(left * (1 - min(articles_reserve, 1.0)) / 60)


def _timeline_start(connect: ConnFactory, qid: str, mode: str) -> date:
    """Last loaded day - lookback, or the history floor."""
    with connect() as con:
        con.execute(TIMELINE_DDL)
        [(last,)] = con.execute(f"SELECT max(date) FROM {TIMELINE_TABLE} WHERE query_id = ? AND mode = ?",
                                [qid, mode]).fetchall()
    return HISTORY_FLOOR if last is None else last - timedelta(days=TIMELINE_LOOKBACK_DAYS)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest GDELT DOC 2.0 article lists and daily timelines into bronze.")
    p.add_argument("--queries", nargs="+", choices=list(QUERIES), default=list(QUERIES))
    p.add_argument("--backfill-since", type=date.fromisoformat, default=None,
                   help="walk backward down to this UTC date (floor 2017-01-01)")
    p.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES,
                   help="wall-clock budget for the WHOLE run (timelines + incremental + backfill, "
                        f"retries included; default {DEFAULT_MAX_MINUTES:g}); 0 = unlimited")
    p.add_argument("--window-hours", type=int, default=DEFAULT_WINDOW_HOURS)
    p.add_argument("--lookback-hours", type=int, default=DEFAULT_LOOKBACK_HOURS)
    p.add_argument("--backfill-window-hours", type=int, default=DEFAULT_BACKFILL_WINDOW_HOURS)
    p.add_argument("--skip-articles", action="store_true", help="do not fetch article lists")
    p.add_argument("--skip-timelines", action="store_true", help="do not fetch daily tone/volume")
    p.add_argument("--check-backfill", action="store_true",
                   help="only report whether the fetch log already covers --backfill-since for every query "
                        "(prints backfill_done=true|false, makes no request, exit 0)")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (one short DuckDB connection per window).

    Exit 1 only for real errors; throttling and a spent budget are warnings (exit 0)."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    if args.check_backfill:
        if args.backfill_since is None:
            raise SystemExit("--check-backfill needs --backfill-since")
        status = backfill_status(args.db, args.backfill_since, args.queries)
        for qid, (lo, holes, done) in status.items():
            print(f"backfill query={qid} oldest_covered={lo} truncated_holes={holes} done={str(done).lower()}")
        print(f"backfill_done={str(all(d for _, _, d in status.values())).lower()}")
        return 0
    deadline = Deadline(args.max_minutes if args.max_minutes and args.max_minutes > 0 else None)
    errors: list[str] = []
    warnings: list[str] = []

    def collect(exc: QueryFailures) -> None:
        """Split failures into errors (exit 1) and throttling warnings."""
        if exc.real:
            errors.append(str(QueryFailures(exc.real)))
        if exc.throttled:
            warnings.append(f"throttled, re-read next run: {sorted(exc.throttled)}")

    if not args.skip_timelines:
        timelines: list[tuple[str, str, int, UpsertCounts]] = []
        try:
            timelines = run_timelines(args.db, deadline=deadline,
                                      articles_reserve=0.0 if args.skip_articles else ARTICLES_RESERVE_SHARE)
        except QueryFailures as exc:
            collect(exc)
            timelines = exc.results  # series committed before the failure: still summarised
        for qid, mode, n, c in timelines:
            print(f"timeline query={qid} mode={mode} points={n} inserted={c.inserted} "
                  f"updated={c.updated} unchanged={c.unchanged}")
    results: list[WindowStats] = []
    if not args.skip_articles:
        try:
            results = run(args.db, args.queries, args.backfill_since, None, args.window_hours,
                          args.lookback_hours, args.backfill_window_hours, deadline=deadline)
        except QueryFailures as exc:
            collect(exc)
            results = exc.results
    by_query: dict[str, list[WindowStats]] = {}
    for s in results:
        by_query.setdefault(s.query_id, []).append(s)
    for qid, stats in by_query.items():
        news = sum((s.news for s in stats), UpsertCounts())
        hits = sum((s.hits for s in stats), UpsertCounts())
        print(f"query={qid} windows={len(stats)} truncated={sum(s.truncated for s in stats)} "
              f"items={sum(s.items for s in stats)} skipped={sum(s.skipped for s in stats)} "
              f"news_inserted={news.inserted} news_updated={news.updated} "
              f"news_unchanged={news.unchanged} hits_inserted={hits.inserted} hits_unchanged={hits.unchanged}")
    if deadline.expired():
        warnings.append("time budget spent; the next run resumes from the fetch log")
    for w in warnings:
        print(f"WARNING: {w}")
    for err in errors:
        print(f"FAILED: {err}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
