"""FRED/ALFRED first release date of each observation -> bronze JSON + DuckDB (insert-only).

Why: bronze.fred keeps only the latest vintage and its `date` is the reference date, not the day the number
became public. The gold layer must only use a value after it was published, so we record, per observation,
the date of its FIRST vintage (ALFRED "initial release", output_type=4).

* Endpoint: GET https://api.stlouisfed.org/fred/series/observations?series_id=..&output_type=4
  &realtime_start=..&realtime_end=..&observation_start=..&observation_end=..&file_type=json&api_key=..
* ALFRED rejects (HTTP 400) a real-time period with too many vintages, and a realtime_end after today
  (9999-12-31 is accepted as "latest"). So we request one window per observation year Y:
  observation [Y-01-01, Y-12-31], realtime [Y-01-01, (Y+1)-01-31]; when (Y+1)-01-31 is in the future the
  realtime_end is 9999-12-31. A value of year Y is always first published after Y-01-01 and, for these
  series, before (Y+1)-01-31 (max observed lag: 15 days), so the window sees its first vintage.
* The backfill starts in the year of the series' first ALFRED vintage (fred/series/vintagedates).
  Observations older than that first vintage come back with realtime_start = that first vintage (a bulk
  load, not a publication date); silver treats such long lags as "unknown" and falls back to a rule.
* Insert-only: the first vintage of an observation never changes, so the load is
  INSERT ... ON CONFLICT (series_id, obs_date) DO NOTHING. A re-read never touches an existing row (no
  update, source_file/loaded_at stay those of the first insert). This is deliberately NOT bronze_upsert
  (which updates rows whose payload changed).
* Incremental (default): from max(obs_date) of the series minus --lookback-days (default 30, more than
  the largest publication lag), so observations that were still unpublished in the last run are picked up.
* The API key comes from FRED_API_KEY (.env or environment) and is never logged nor written: URLs go through
  common.redact_url (api_key=***), errors only carry redacted URLs, and the JSON body does not echo the key.

Usage:
    python -m ingestion.fred_first_release                       # all series, incremental
    python -m ingestion.fred_first_release --series DGS10 --full # full backfill of one series
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import requests

from ingestion.bronze_upsert import check_unique_keys, run_in_transaction, stamp_frame
from ingestion.common import (
    BRONZE_DIR,
    DEFAULT_DB_PATH,
    HttpResponse,
    connect_db,
    get_with_retry,
    make_session,
    setup_logging,
    today_br,
    write_immutable_json,
)
from ingestion.fred import MISSING, load_api_key

logger = logging.getLogger("ingestion.fred_first_release")

OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
VINTAGES_URL = "https://api.stlouisfed.org/fred/series/vintagedates"
SOURCE = "fred_first_release"
OUTPUT_TYPE_INITIAL_RELEASE = "4"
LATEST_REALTIME = "9999-12-31"
DEFAULT_LOOKBACK_DAYS = 30
REQUEST_PAUSE_S = 0.6  # FRED allows 120 requests/minute

SERIES: tuple[str, ...] = ("DCOILBRENTEU", "DGS10", "DGS2", "DFF", "VIXCLS", "DTWEXBGS", "DEXBZUS")

TABLE = "bronze.fred_first_release"
KEY_COLS = ["series_id", "obs_date"]
COLUMNS = KEY_COLS + ["first_release_date", "value", "value_raw", "source_file", "loaded_at"]
DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {TABLE} (
    series_id           VARCHAR   NOT NULL,
    obs_date            DATE      NOT NULL,   -- reference date of the observation
    first_release_date  DATE      NOT NULL,   -- realtime_start of its first ALFRED vintage
    value               DOUBLE,               -- first-release value (NULL when '.')
    value_raw           VARCHAR   NOT NULL,
    source_file         VARCHAR   NOT NULL,
    loaded_at           TIMESTAMP NOT NULL,   -- UTC, first (and only) insert
    PRIMARY KEY (series_id, obs_date)
);
"""


class SeriesFailed(RuntimeError):
    """One or more series failed; the others were still loaded (each window is committed on its own)."""


@dataclass(frozen=True)
class Window:
    """One ALFRED request: observation year window plus its real-time period."""

    obs_start: date
    obs_end: date
    realtime_start: date
    realtime_end: str  # ISO date or 9999-12-31


@dataclass(frozen=True)
class SeriesStats:
    """Outcome of one series run. fetched = duplicates + inserted + already_present."""

    series_id: str
    windows: int
    fetched: int
    duplicates: int
    inserted: int
    already_present: int


def year_windows(start: date, end: date, today: date) -> list[Window]:
    """Yearly windows covering observations in [start, end] (see module docstring)."""
    windows = []
    for year in range(start.year, end.year + 1):
        obs_start = max(start, date(year, 1, 1))
        obs_end = min(end, date(year, 12, 31))
        rt_end = date(year + 1, 1, 31)
        windows.append(Window(obs_start, obs_end, date(year, 1, 1),
                              rt_end.isoformat() if rt_end <= today else LATEST_REALTIME))
    return windows


def first_vintage_date(session: requests.Session, api_key: str, series_id: str) -> date:
    """Date of the series' first ALFRED vintage."""
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json",
              "limit": "1", "sort_order": "asc"}
    body = get_with_retry(session, VINTAGES_URL, params, timeout_s=60.0).json()
    dates = body.get("vintage_dates") if isinstance(body, dict) else None
    if not dates:
        raise RuntimeError(f"{series_id}: no vintage dates in ALFRED")
    return date.fromisoformat(dates[0])


def fetch_window(session: requests.Session, api_key: str, series_id: str,
                 window: Window) -> tuple[HttpResponse, list[dict[str, Any]]]:
    """Initial-release observations of one window."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "output_type": OUTPUT_TYPE_INITIAL_RELEASE,
        "observation_start": window.obs_start.isoformat(),
        "observation_end": window.obs_end.isoformat(),
        "realtime_start": window.realtime_start.isoformat(),
        "realtime_end": window.realtime_end,
    }
    resp = get_with_retry(session, OBS_URL, params, timeout_s=120.0)
    body = resp.json()
    obs = body.get("observations") if isinstance(body, dict) else None
    if not isinstance(obs, list):
        raise RuntimeError(f"unexpected ALFRED payload for {series_id}: {str(body)[:200]}")
    if body.get("count", len(obs)) > len(obs):
        raise RuntimeError(f"{series_id}: {body['count']} observations but only {len(obs)} returned")
    return resp, obs


def parse_records(series_id: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Type the records; a bad record fails the window with context (no secrets here)."""
    rows = []
    for idx, rec in enumerate(records):
        try:
            raw = rec["value"]
            if not isinstance(raw, str):
                raise TypeError(f"value {raw!r} is not a string")
            rows.append({
                "series_id": series_id,
                "obs_date": date.fromisoformat(rec["date"]),
                "first_release_date": date.fromisoformat(rec["realtime_start"]),
                "value": None if raw == MISSING else float(raw),
                "value_raw": raw,
            })
        except (KeyError, ValueError, TypeError) as exc:
            base = next(t for t in (KeyError, TypeError, ValueError) if isinstance(exc, t))
            raise base(f"{series_id} record #{idx} {str(rec)[:200]} ({type(exc).__name__}: {exc})") from exc
    return rows


def bronze_path(series_id: str, window: Window, run_ts: datetime) -> Path:
    """Immutable bronze file path for one request."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    return (BRONZE_DIR / SOURCE / f"series={series_id}"
            / f"{stamp}_{window.obs_start:%Y%m%d}_{window.obs_end:%Y%m%d}.json")


def persist_bronze(series_id: str, window: Window, run_ts: datetime, resp: HttpResponse,
                   records: list[dict[str, Any]]) -> Path:
    """Write the ALFRED response plus metadata; the stored URL is already redacted."""
    path = bronze_path(series_id, window, run_ts)
    write_immutable_json(path, {
        "metadata": {
            "source": SOURCE,
            "series_id": series_id,
            "ingested_at_utc": run_ts.isoformat(),
            "url": resp.url,  # redact_url(...) -> api_key=***
            "http_status": resp.status,
            "output_type": OUTPUT_TYPE_INITIAL_RELEASE,
            "observation_start": window.obs_start.isoformat(),
            "observation_end": window.obs_end.isoformat(),
            "realtime_start": window.realtime_start.isoformat(),
            "realtime_end": window.realtime_end,
            "record_count": len(records),
        },
        "response": resp.json(),
    })
    return path


def ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/table if missing."""
    con.execute(DDL)


def insert_new(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Insert rows whose key is not in the table yet (ON CONFLICT DO NOTHING); returns rows inserted."""
    if frame.empty:
        return 0
    check_unique_keys(frame, KEY_COLS)

    def _insert() -> int:
        before = con.execute(f"SELECT count(*) FROM {TABLE}").fetchall()[0][0]
        con.register("incoming_first_release", frame)
        try:
            con.execute(f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) "
                        f"SELECT {', '.join(COLUMNS)} FROM incoming_first_release "
                        f"ON CONFLICT ({', '.join(KEY_COLS)}) DO NOTHING")
        finally:
            con.unregister("incoming_first_release")
        return con.execute(f"SELECT count(*) FROM {TABLE}").fetchall()[0][0] - before

    return run_in_transaction(con, _insert)


def resolve_start(con: duckdb.DuckDBPyConnection, session: requests.Session, api_key: str,
                  series_id: str, full: bool, lookback_days: int) -> date:
    """Incremental start (last obs - lookback) or, for a full/first load, the first vintage year."""
    if not full:
        last = con.execute(f"SELECT max(obs_date) FROM {TABLE} WHERE series_id = ?", [series_id]).fetchall()[0][0]
        if last is not None:
            return last - timedelta(days=lookback_days)
    return date(first_vintage_date(session, api_key, series_id).year, 1, 1)


def ingest_series(con: duckdb.DuckDBPyConnection, session: requests.Session, api_key: str, series_id: str,
                  end: date, full: bool = False, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> SeriesStats:
    """All windows of one series; each window is persisted and committed on its own."""
    start = resolve_start(con, session, api_key, series_id, full, lookback_days)
    windows = year_windows(start, end, today_br())
    fetched = duplicates = inserted = 0
    for i, window in enumerate(windows):
        if i:
            time.sleep(REQUEST_PAUSE_S)
        run_ts = datetime.now(timezone.utc)
        resp, records = fetch_window(session, api_key, series_id, window)
        path = persist_bronze(series_id, window, run_ts, resp, records)
        frame = pd.DataFrame(parse_records(series_id, records),
                             columns=["series_id", "obs_date", "first_release_date", "value", "value_raw"])
        deduped = frame.drop_duplicates(KEY_COLS, keep="first")
        n_new = insert_new(con, stamp_frame(deduped, path, run_ts)[COLUMNS])
        fetched += len(records)
        duplicates += len(frame) - len(deduped)
        inserted += n_new
        logger.debug("%s %s..%s: %d records, %d new", series_id, window.obs_start, window.obs_end,
                     len(records), n_new)
    stats = SeriesStats(series_id, len(windows), fetched, duplicates, inserted, fetched - duplicates - inserted)
    logger.info("%s %s..%s: %s", series_id, start, end, stats)
    return stats


def run(con: duckdb.DuckDBPyConnection, series: list[str] | None = None, end: date | None = None,
        full: bool = False, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> list[SeriesStats]:
    """Ingest the given series (default: all) on an open connection."""
    ensure_table(con)
    api_key = load_api_key()
    session = make_session()
    end = end or today_br()
    results, failed = [], []
    for sid in series or SERIES:
        try:
            results.append(ingest_series(con, session, api_key, sid, end, full, lookback_days))
        except Exception:  # isolate: one bad series must not abort the others (committed windows stay)
            logger.exception("%s FAILED; continuing with the next series", sid)
            failed.append(sid)
    if failed:
        raise SeriesFailed(f"first-release series failed: {failed} (ok: {[r.series_id for r in results]})")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest ALFRED first-release dates into bronze (insert-only).")
    p.add_argument("--series", nargs="+", default=list(SERIES))
    p.add_argument("--full", action="store_true", help="re-read from the first vintage year (inserts only missing rows)")
    p.add_argument("--end", type=date.fromisoformat, default=None, help="last observation date; default today (BRT)")
    p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    with connect_db(args.db) as con:
        try:
            results = run(con, args.series, args.end, args.full, args.lookback_days)
        except SeriesFailed as exc:
            logger.error("%s", exc)
            return 1
    for s in results:
        print(f"series={s.series_id} windows={s.windows} fetched={s.fetched} duplicates={s.duplicates} "
              f"inserted={s.inserted} already_present={s.already_present}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
