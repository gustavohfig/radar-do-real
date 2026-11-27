"""FRED (St. Louis Fed) series observations -> bronze JSON + DuckDB.

* Endpoint: GET https://api.stlouisfed.org/fred/series/observations
  ?series_id=..&api_key=..&file_type=json&observation_start=YYYY-MM-DD (key required).
* Up to 100000 observations per request (default limit), sorted ascending: one request per
  series covers the full daily history, so there is no paging.
* Missing observations come as value "." (e.g. US holidays). They are KEPT in bronze with
  value NULL and value_raw "." so the silver layer sees the gap explicitly.
* The API key is read from FRED_API_KEY (.env or environment). It is never logged nor
  written: URLs go through common.redact_url (api_key=***) and FRED's JSON body does not
  echo the key.

Usage:
    python -m ingestion.fred                      # all catalog series, incremental
    python -m ingestion.fred --series DGS10 DFF --start 2020-01-01
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import requests
from dotenv import load_dotenv

from ingestion.bronze_upsert import UpsertCounts, stamp_frame, upsert_frame
from ingestion.common import (
    BRONZE_DIR,
    DEFAULT_DB_PATH,
    PROJECT_ROOT,
    HttpResponse,
    connect_db,
    get_with_retry,
    make_session,
    setup_logging,
    today_br,
    write_immutable_json,
)

logger = logging.getLogger("ingestion.fred")

BASE_URL = "https://api.stlouisfed.org/fred/series/observations"
SOURCE = "fred"
MISSING = "."
DEFAULT_HISTORY_START = date(1950, 1, 1)
DEFAULT_LOOKBACK_DAYS = 30  # DTWEXBGS/DEXBZUS are published weekly (H.10); Brent gets late fixes
REQUEST_PAUSE_S = 1.0  # FRED allows 120 requests/minute

SERIES_CATALOG: dict[str, str] = {
    "DTWEXBGS": "Nominal Broad U.S. Dollar Index (Jan 2006=100), daily, weekly release",
    "DGS10": "US Treasury 10-year constant maturity yield (%), daily",
    "DGS2": "US Treasury 2-year constant maturity yield (%), daily",
    "DFF": "Federal Funds effective rate (%), daily incl. weekends",
    "VIXCLS": "CBOE VIX close (index), daily",
    "DCOILBRENTEU": "Brent crude spot, Europe (US$/barrel), daily",
    "DEXBZUS": "BRL per USD noon buying rate NY (H.10), daily, weekly release",
}

TABLE = "bronze.fred"
KEY_COLS = ["series_id", "date"]
COLUMNS = KEY_COLS + ["value", "value_raw", "realtime_start", "source_file", "loaded_at"]
DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {TABLE} (
    series_id       VARCHAR   NOT NULL,
    date            DATE      NOT NULL,
    value           DOUBLE,               -- NULL when FRED sends '.' (missing)
    value_raw       VARCHAR   NOT NULL,   -- as sent by FRED, '.' included
    realtime_start  DATE      NOT NULL,   -- FRED vintage date of the value
    source_file     VARCHAR   NOT NULL,
    loaded_at       TIMESTAMP NOT NULL,   -- UTC; last insert or change of value_raw
    PRIMARY KEY (series_id, date)
);
"""


@dataclass(frozen=True)
class SeriesStats:
    """Outcome of one series run. fetched = duplicates + inserted + updated + unchanged."""

    series_id: str
    fetched: int
    missing: int
    duplicates: int
    counts: UpsertCounts


def load_api_key() -> str:
    """FRED key from .env or the environment; raises without revealing anything."""
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        raise RuntimeError("FRED_API_KEY is not set (.env or environment)")
    return key


def fetch_series(session: requests.Session, api_key: str, series_id: str, start: date, end: date) -> tuple[HttpResponse, list[dict[str, Any]]]:
    """Fetch observations of one series for [start, end]."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start.isoformat(),
        "observation_end": end.isoformat(),
    }
    resp = get_with_retry(session, BASE_URL, params, timeout_s=60.0)
    body = resp.json()
    obs = body.get("observations") if isinstance(body, dict) else None
    if not isinstance(obs, list):
        raise RuntimeError(f"unexpected FRED payload for {series_id}: {str(body)[:200]}")
    if body.get("count", len(obs)) > len(obs):
        raise RuntimeError(f"{series_id}: {body['count']} observations but only {len(obs)} returned (paging needed)")
    return resp, obs


def parse_record(series_id: str, rec: dict[str, Any]) -> dict[str, Any]:
    """Validate and type one FRED observation; '.' becomes value None."""
    raw = rec["value"]
    if not isinstance(raw, str):
        raise TypeError(f"value {raw!r} is not a string")
    value = None if raw == MISSING else float(raw)
    if value is not None and not math.isfinite(value):
        raise ValueError(f"non-finite value {raw!r}")
    return {
        "series_id": series_id,
        "date": date.fromisoformat(rec["date"]),
        "value": value,
        "value_raw": raw,
        "realtime_start": date.fromisoformat(rec["realtime_start"]),
    }


def parse_records(series_id: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse all observations; any bad record fails the series with context (no secrets here)."""
    rows = []
    for idx, rec in enumerate(records):
        try:
            rows.append(parse_record(series_id, rec))
        except (KeyError, ValueError, TypeError) as exc:
            msg = f"{series_id} record #{idx} {str(rec)[:200]} ({type(exc).__name__}: {exc})"
            base = next(t for t in (KeyError, TypeError, ValueError) if isinstance(exc, t))
            raise base(msg) from exc
    return rows


def bronze_path(series_id: str, start: date, end: date, run_ts: datetime) -> Path:
    """Immutable bronze file path for one request of one run."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    return BRONZE_DIR / SOURCE / f"series={series_id}" / f"{stamp}_{start:%Y%m%d}_{end:%Y%m%d}.json"


def persist_bronze(series_id: str, start: date, end: date, run_ts: datetime,
                   resp: HttpResponse, records: list[dict[str, Any]]) -> Path:
    """Write the FRED response plus metadata; the URL stored is already redacted."""
    path = bronze_path(series_id, start, end, run_ts)
    payload = {
        "metadata": {
            "source": SOURCE,
            "series_id": series_id,
            "series_name": SERIES_CATALOG.get(series_id),
            "ingested_at_utc": run_ts.isoformat(),
            "url": resp.url,  # HttpResponse.url is redact_url(...) -> api_key=***
            "http_status": resp.status,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
            "record_count": len(records),
        },
        "response": resp.json(),
    }
    write_immutable_json(path, payload)
    return path


def ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/table if missing."""
    con.execute(DDL)


def resolve_start(con: duckdb.DuckDBPyConnection, series_id: str, start: date | None, lookback_days: int) -> date:
    """Explicit start wins; otherwise last loaded date minus lookback, or full history."""
    if start is not None:
        return start
    row = con.execute(f"SELECT max(date) FROM {TABLE} WHERE series_id = ?", [series_id]).fetchall()[0]
    last = row[0] if row else None
    return DEFAULT_HISTORY_START if last is None else last - timedelta(days=lookback_days)


def build_frame(rows: list[dict[str, Any]], path: Path, run_ts: datetime) -> pd.DataFrame:
    """Rows -> frame with the table columns, deduped on the key (last wins)."""
    frame = pd.DataFrame(rows, columns=["series_id", "date", "value", "value_raw", "realtime_start"])
    frame = frame.drop_duplicates(KEY_COLS, keep="last")
    return stamp_frame(frame, path, run_ts)[COLUMNS]


def ingest_series(con: duckdb.DuckDBPyConnection, session: requests.Session, api_key: str,
                  series_id: str, start: date | None, end: date,
                  lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> SeriesStats:
    """Fetch, persist bronze and upsert one series."""
    run_ts = datetime.now(timezone.utc)
    eff_start = resolve_start(con, series_id, start, lookback_days)
    resp, records = fetch_series(session, api_key, series_id, eff_start, end)
    path = persist_bronze(series_id, eff_start, end, run_ts, resp, records)
    rows = parse_records(series_id, records)
    frame = build_frame(rows, path, run_ts)
    counts = upsert_frame(con, TABLE, frame, KEY_COLS, "value_raw")
    missing = sum(r["value"] is None for r in rows)
    stats = SeriesStats(series_id, len(records), missing, len(records) - len(frame), counts)
    logger.info("%s %s..%s: %s -> %s", series_id, eff_start, end, stats, path.name)
    return stats


def run(con: duckdb.DuckDBPyConnection, series: list[str], start: date | None = None,
        end: date | None = None, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[SeriesStats]:
    """Ingest the given series sequentially on an open connection."""
    ensure_table(con)
    api_key = load_api_key()
    session = make_session()
    end = end or today_br()
    results = []
    for i, sid in enumerate(series):
        if i:
            time.sleep(REQUEST_PAUSE_S)
        results.append(ingest_series(con, session, api_key, sid, start, end, lookback_days))
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest FRED series into bronze (JSON + DuckDB).")
    p.add_argument("--series", nargs="+", default=list(SERIES_CATALOG), help="FRED series ids")
    p.add_argument("--start", type=date.fromisoformat, default=None,
                   help="YYYY-MM-DD; default = last loaded date - lookback, or full history")
    p.add_argument("--end", type=date.fromisoformat, default=None, help="YYYY-MM-DD; default = today (America/Sao_Paulo)")
    p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    with connect_db(args.db) as con:
        results = run(con, args.series, args.start, args.end, args.lookback_days)
    for s in results:
        print(f"series={s.series_id} fetched={s.fetched} missing={s.missing} duplicates={s.duplicates} "
              f"inserted={s.counts.inserted} updated={s.counts.updated} unchanged={s.counts.unchanged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
