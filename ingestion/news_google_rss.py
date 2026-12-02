"""Google News RSS search -> bronze JSON + DuckDB (bronze.news, news_query_hit, news_fetch_log).

What was verified on the feed (nov/2026, no key):

* Endpoint: GET https://news.google.com/rss/search?q=<query>&hl=pt-BR&gl=BR&ceid=BR:pt-419
  (English edition: hl=en-US&gl=US&ceid=US:en). RSS 2.0, UTF-8, parsed with the stdlib
  xml.etree.ElementTree. The query accepts OR, quotes and the operators `when:Nd`/`when:Nh`
  and `after:YYYY-MM-DD before:YYYY-MM-DD`.
* **Hard cap of 100 items per request, no paging.** A broad query ('dólar') over one day
  already hits 100, so the module slices by day (`after:D before:D+1`) and uses narrow
  topical queries; `truncated` in bronze.news_fetch_log flags windows that hit the cap.
* **after/before are days in US Pacific time**: `after:2026-11-20 before:2026-11-21`
  returned items from 2026-11-20 08:00 UTC to 2026-11-21 08:00 UTC (both ends included, so
  consecutive windows overlap at midnight; the dedupe absorbs it). The fetch log stores
  the window as Pacific midnights converted to UTC.
* **History**: after/before goes far back (one item in May/2010 for 'dólar') but the index
  thins out fast: 'dólar' gave ~60 items/day in jun/2026, 6 in jun/2025, 5 in jan/2024.
  Google News is the recent/daily source; GDELT is the historical one.
* pubDate is RFC 822 in GMT. Items whose pubDate is exactly midnight Pacific
  (08:00:00 UTC in winter, 07:00:00 in summer) only carry the day: published_precision =
  'date' for them (heuristic: a real article stamped at 00:00:00 PT is rare).
* **pubDate is not stable**: the same article (same link) came with pubDate 02:52:33 GMT in
  the 25/nov window and 11:52:33 GMT (exactly +9 h) in the 26/nov window, in the same
  minute. So pubDate is excluded from the change-detection payload (record_raw): a shift
  of pubDate ALONE does not update the row. But when something else changes (Google also
  alternates title/publisher versions, e.g. "Itatiaia" vs "Rádio Itatiaia"), the upsert
  replaces the WHOLE row, so published_at_utc/published_raw then take the pubDate of that
  later answer. published_at_utc is therefore "a pubDate Google gave", not necessarily the
  first one; the bronze files keep every version. For the gold (no look-ahead), the safe
  availability time of a live-collected article is `news_query_hit.loaded_at` (first time
  the query saw it).
* `<link>` and `<guid>` are an opaque Google redirector id (`news.google.com/rss/articles/
  <id>?oc=5`), the same for the article across queries and editions; the publisher URL is
  NOT in the feed (resolving it needs a browser-like redirect, so we do not). `<source
  url=...>` gives the publisher name and home page. Key = hash of the link without `oc`.
* `<title>` ends with " - <publisher>" (stripped into `title`, kept in record_raw);
  `<description>` is only an HTML link with the same title + publisher (no snippet), so
  `description` is kept only when it says something else. Text for the LLM = the title.
* No throttling seen: 15 requests in 11 s all returned 200. We still pause 1 s between
  requests. Feed terms: "personal, non-commercial use" (portfolio project, links only).

Usage:
    python -m ingestion.news_google_rss                      # incremental (last day fetched - 1)
    python -m ingestion.news_google_rss --start 2026-10-01   # backfill by day from a date
    python -m ingestion.news_google_rss --queries pt_cambio en_fed
"""

from __future__ import annotations

import argparse
import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import duckdb
import requests

from ingestion.bronze_upsert import UpsertCounts
from ingestion.common import (
    BRONZE_DIR,
    DEFAULT_DB_PATH,
    HttpResponse,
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
    QueryFailures,
    canonical_json,
    check_bad_item_share,
    conn_factory,
    ensure_tables,
    html_to_text,
    load_batch,
    make_news_id,
    naive_utc,
    normalize_url,
)

logger = logging.getLogger("ingestion.news_google_rss")

BASE_URL = "https://news.google.com/rss/search"
SOURCE = "google_news"
ITEM_CAP = 100
PACIFIC = ZoneInfo("America/Los_Angeles")  # timezone of after:/before: days
REQUEST_PAUSE_S = 1.0
DEFAULT_INITIAL_DAYS = 7     # empty log and no --start: last 7 days
DEFAULT_LOOKBACK_DAYS = 1    # re-read the last fetched day (late items, midnight overlap)

EDITIONS: dict[str, dict[str, str]] = {
    "pt": {"hl": "pt-BR", "gl": "BR", "ceid": "BR:pt-419"},
    "en": {"hl": "en-US", "gl": "US", "ceid": "US:en"},
}


@dataclass(frozen=True)
class NewsQuery:
    """One topical query: id (stable, part of the keys), edition, text, theme."""

    query_id: str
    edition: str
    text: str
    theme: str


QUERIES: dict[str, NewsQuery] = {q.query_id: q for q in [
    NewsQuery("pt_cambio", "pt", '"dólar" OR "câmbio"', "fx"),
    NewsQuery("pt_bc_copom", "pt", 'Copom OR Selic OR "Banco Central" OR Galípolo', "monetary_br"),
    NewsQuery("pt_fiscal_v2", "pt", '"arcabouço fiscal" OR "meta fiscal" OR "risco fiscal" OR "resultado primário" OR "dívida bruta"', "fiscal_br"),
    NewsQuery("pt_risco_brasil_v2", "pt", '"risco-país" OR "risco Brasil" OR "CDS do Brasil" OR "rating do Brasil" OR "fluxo cambial"', "risk_br"),
    NewsQuery("pt_fed_eua_v2", "pt", '"Federal Reserve" OR "Fed" juros OR "Treasuries" OR "payroll dos EUA"', "fed_us"),
    NewsQuery("pt_commodities", "pt", 'petróleo OR "minério de ferro" OR commodities', "commodities"),
    NewsQuery("en_fed_v2", "en", '"Federal Reserve" OR "Fed rate" OR "Fed chair" OR "Jerome Powell" OR "Treasury yields"', "fed_us"),
    NewsQuery("en_dollar", "en", '"dollar index" OR "U.S. dollar" OR "emerging market currencies"', "fx_global"),
    NewsQuery("en_brazil", "en", '"Brazilian real" OR "Brazil central bank" OR "Brazil fiscal" OR "Brazil economy"', "fx"),
]}

# Queries no longer fetched. Their rows stay in bronze (immutable) under the old query_id;
# the silver should drop hits whose ONLY query is one of these (measured on 60 days of data).
RETIRED_QUERIES: dict[str, str] = {
    "pt_risco_brasil": '"CDS" matches the Portuguese party CDS-PP: 70% of hits were Portugal politics',
    "en_fed": "bare Powell matched athletes and other Powells: 34% of hits had Powell without any Fed/market word",
    "pt_fiscal": '"contas públicas"/"dívida pública" pulled Portugal budget news (OE2027): ~6% of hits',
    "pt_fed_eua": 'bare "payroll" matched Brazilian payroll/HR news; narrowed to "payroll dos EUA"',
}


@dataclass(frozen=True)
class WindowStats:
    """One request. items = news + duplicates (in-request repeats)."""

    query_id: str
    day: date
    items: int
    truncated: bool
    news: UpsertCounts
    hits: UpsertCounts
    skipped: int = 0  # items skipped (bad URL or malformed), logged as WARNING


def window_bounds_utc(day: date) -> tuple[datetime, datetime]:
    """[day 00:00 PT, day+1 00:00 PT] as naive UTC (Google after:/before: semantics)."""
    start = datetime.combine(day, dtime(0), PACIFIC)
    end = datetime.combine(day + timedelta(days=1), dtime(0), PACIFIC)
    return naive_utc(start), naive_utc(end)


def search_text(query: NewsQuery, day: date) -> str:
    """Query text restricted to one Pacific day."""
    return f"{query.text} after:{day.isoformat()} before:{(day + timedelta(days=1)).isoformat()}"


def fetch(session: requests.Session, query: NewsQuery, day: date) -> HttpResponse:
    """GET the RSS of one query/day (retry on network errors, 429 and 5xx)."""
    params = {"q": search_text(query, day), **EDITIONS[query.edition]}
    return get_with_retry(session, BASE_URL, params, timeout_s=30.0, expect_json=False,
                          policy=RetryPolicy(attempts=5, base_delay_s=5.0, max_delay_s=120.0))


def parse_pubdate(raw: str) -> tuple[datetime, str]:
    """RFC 822 pubDate -> (naive UTC, precision)."""
    ts = parsedate_to_datetime(raw)
    local = ts.astimezone(PACIFIC)
    precision = "date" if (local.hour, local.minute, local.second) == (0, 0, 0) else "datetime"
    return naive_utc(ts), precision


def item_to_dict(item: ET.Element) -> dict[str, Any]:
    """Raw RSS item as a plain dict (what goes to record_raw)."""
    src = item.find("source")
    return {
        "title": item.findtext("title"),
        "link": item.findtext("link"),
        "guid": item.findtext("guid"),
        "pubDate": item.findtext("pubDate"),
        "description": item.findtext("description"),
        "source": None if src is None else src.text,
        "source_url": None if src is None else src.get("url"),
    }


def parse_items(xml_text: str) -> list[dict[str, Any]]:
    """All <item> of a feed as dicts; a body that is not RSS raises ValueError."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Google News body is not XML ({exc}): {xml_text[:200]!r}") from exc
    if root.tag != "rss" or root.find("channel") is None:
        raise ValueError(f"unexpected Google News document <{root.tag}>")
    return [item_to_dict(i) for i in root.findall("./channel/item")]


def clean_title(title: str, publisher: str | None) -> str:
    """Drop the ' - Publisher' suffix Google appends to every title."""
    title = title.strip()
    if publisher and title.endswith(f" - {publisher.strip()}"):
        return title[: -len(publisher.strip()) - 3].rstrip()
    return title


def build_row(rec: dict[str, Any], query: NewsQuery) -> dict[str, Any]:
    """Typed bronze.news row for one RSS item."""
    link = rec["link"]
    if not link or not rec["title"] or not rec["pubDate"]:
        raise ValueError("item without link/title/pubDate")
    try:
        url_norm = normalize_url(link)
    except ValueError as exc:
        raise BadUrlError(str(exc)) from exc
    published, precision = parse_pubdate(rec["pubDate"])
    title = clean_title(rec["title"], rec["source"])
    desc = html_to_text(rec["description"])
    if desc is not None and desc.split() == f"{title} {rec['source'] or ''}".split():
        desc = None  # only repeats title + publisher
    host = urlsplit(rec["source_url"]).hostname if rec["source_url"] else None
    edition = EDITIONS[query.edition]
    return {
        "news_id": make_news_id(SOURCE, url_norm),
        "source": SOURCE,
        "url": link,
        "url_normalized": url_norm,
        "title": title,
        "description": desc,
        "publisher": rec["source"],
        "publisher_url": rec["source_url"],
        "domain": host.removeprefix("www.") if host else None,
        "language": edition["hl"],
        "source_country": edition["gl"],
        "published_at_utc": published,
        "published_raw": rec["pubDate"],
        "published_precision": precision,
        "loaded_by_query_id": query.query_id,
        # pubDate is volatile (see module docstring): it stays out of the change payload, so
        # the first pubDate seen for the article is kept and later shifts do not flip the row.
        "record_raw": canonical_json({k: v for k, v in rec.items() if k != "pubDate"}),
    }


def build_rows(records: list[dict[str, Any]], query: NewsQuery, day: date) -> list[dict[str, Any]]:
    """Rows for every usable item. An unusable URL or a malformed item (missing link/title/pubDate,
    pubDate that does not parse) is skipped with a WARNING; the window fails only when most items are
    malformed (news_common.check_bad_item_share)."""
    rows, malformed = [], 0
    for idx, rec in enumerate(records):
        try:
            rows.append(build_row(rec, query))
        except BadUrlError as exc:
            logger.warning("%s %s item #%d skipped (bad URL): %s", query.query_id, day, idx, exc)
        except ITEM_ERRORS as exc:
            malformed += 1
            logger.warning("%s %s item #%d skipped (malformed: %s: %s): %s", query.query_id, day, idx,
                           type(exc).__name__, exc, str(rec)[:200])
    check_bad_item_share(len(records), malformed, f"{query.query_id} {day}")
    return rows


def bronze_path(query_id: str, day: date, run_ts: datetime) -> Path:
    """Immutable bronze file for one request."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    return BRONZE_DIR / "news_google_rss" / f"query={query_id}" / f"{stamp}_{day:%Y%m%d}.json"


def persist_bronze(query: NewsQuery, day: date, run_ts: datetime, resp: HttpResponse,
                   n_items: int | None, parse_error: str | None = None) -> Path:
    """Write the raw answer (string) plus metadata BEFORE parsing problems are raised, so an
    unexpected page (captcha, consent wall) is kept for diagnosis (n_items None, parse_error)."""
    path = bronze_path(query.query_id, day, run_ts)
    w_start, w_end = window_bounds_utc(day)
    write_immutable_json(path, {
        "metadata": {
            "source": SOURCE,
            "query_id": query.query_id,
            "query_text": search_text(query, day),
            "theme": query.theme,
            "edition": EDITIONS[query.edition],
            "window_day_pacific": day.isoformat(),
            "window_start_utc": w_start.isoformat(),
            "window_end_utc": w_end.isoformat(),
            "ingested_at_utc": run_ts.isoformat(),
            "url": resp.url,
            "http_status": resp.status,
            "content_type": resp.content_type,
            "record_count": n_items,
            "truncated": n_items is not None and n_items >= ITEM_CAP,
            "parse_error": parse_error,
        },
        "response": {"format": "rss+xml", "body": resp.text},
    })
    return path


def ingest_window(connect: ConnFactory, session: requests.Session, query: NewsQuery, day: date) -> WindowStats:
    """Fetch, persist and load one query/day."""
    run_ts = datetime.now(timezone.utc)
    resp = fetch(session, query, day)
    try:
        records, error = parse_items(resp.text), None
    except ValueError as exc:  # not RSS / invalid XML (captcha, consent page)
        records, error = None, exc
    path = persist_bronze(query, day, run_ts, resp, None if records is None else len(records),
                          None if error is None else str(error))
    if error is not None:
        raise error
    rows = build_rows(records, query, day)
    w_start, w_end = window_bounds_utc(day)
    hits = [{"news_id": r["news_id"], "query_id": query.query_id, "source": SOURCE,
             "hit_raw": query.query_id} for r in rows]
    log = [{"source": SOURCE, "query_id": query.query_id, "window_start_utc": w_start,
            "window_end_utc": w_end, "fetched_at_utc": naive_utc(run_ts),
            "query_text": search_text(query, day), "http_status": resp.status,
            "item_count": len(records), "truncated": len(records) >= ITEM_CAP}]
    with connect() as con:
        news_c, hit_c, _ = load_batch(con, rows, hits, log, path, run_ts)
    stats = WindowStats(query.query_id, day, len(records), len(records) >= ITEM_CAP, news_c, hit_c,
                        skipped=len(records) - len(rows))
    logger.info("%s %s: items=%d skipped=%d truncated=%s news=%s hits=%s", query.query_id, day,
                len(records), stats.skipped, stats.truncated, news_c, hit_c)
    return stats


def resolve_start(connect: ConnFactory, query: NewsQuery, start: date | None, today: date,
                  lookback_days: int) -> date:
    """Explicit start wins; else last fetched Pacific day - lookback; else today - initial days."""
    if start is not None:
        return start
    with connect() as con:
        ensure_tables(con)
        [(last,)] = con.execute(
            f"SELECT max(window_start_utc) FROM {LOG_TABLE} WHERE source = ? AND query_id = ?",
            [SOURCE, query.query_id]).fetchall()
    if last is None:
        return today - timedelta(days=DEFAULT_INITIAL_DAYS - 1)
    last_day = last.replace(tzinfo=timezone.utc).astimezone(PACIFIC).date()
    return last_day - timedelta(days=lookback_days)


def run(con_or_path: duckdb.DuckDBPyConnection | Path, query_ids: list[str] | None = None,
        start: date | None = None, end: date | None = None,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[WindowStats]:
    """Ingest every query, one request per Pacific day in [start, end].

    Failures are isolated per query: a query that fails stops (it resumes from its last
    logged day next run) and the others go on; QueryFailures is raised at the end, carrying
    the committed WindowStats in `.results`."""
    connect = conn_factory(con_or_path)
    with connect() as con:
        ensure_tables(con)
    session = make_session()
    session.headers["Accept"] = "application/rss+xml, application/xml;q=0.9, */*;q=0.1"
    today = datetime.now(PACIFIC).date()
    end = min(end or today, today)
    results: list[WindowStats] = []
    failures: dict[str, str] = {}
    requested = 0
    for qid in query_ids or list(QUERIES):
        query = QUERIES[qid]
        try:
            day = resolve_start(connect, query, start, today, lookback_days)
            while day <= end:
                if requested:
                    time.sleep(REQUEST_PAUSE_S)
                requested += 1
                results.append(ingest_window(connect, session, query, day))
                day += timedelta(days=1)
        except Exception as exc:  # isolate the query; reported at the end
            logger.exception("%s FAILED; it resumes from its last logged day next run", qid)
            failures[qid] = f"{type(exc).__name__}: {exc}"
    if failures:
        raise QueryFailures(failures, results=results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest Google News RSS searches into bronze.")
    p.add_argument("--queries", nargs="+", choices=list(QUERIES), default=list(QUERIES))
    p.add_argument("--start", type=date.fromisoformat, default=None,
                   help="first Pacific day (YYYY-MM-DD); default = last fetched day - lookback")
    p.add_argument("--end", type=date.fromisoformat, default=None, help="last Pacific day; default today")
    p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (one short DuckDB connection per request)."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    errors: list[str] = []
    results: list[WindowStats] = []
    try:
        results = run(args.db, args.queries, args.start, args.end, args.lookback_days)
    except QueryFailures as exc:
        errors.append(str(exc))
        results = exc.results  # windows committed before the failure: still summarised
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
    for err in errors:
        print(f"FAILED: {err}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
