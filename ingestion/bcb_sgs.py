"""BCB SGS (Sistema Gerenciador de Series Temporais) ingestion -> bronze JSON + DuckDB.

Generic by series code. Main use: series 1 (USD/BRL PTAX sell) and 10813 (USD/BRL buy).
See ingestion/README.md for the API findings this module relies on. Key facts:

* Endpoint: GET https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados
  ?formato=json&dataInicial=dd/mm/aaaa&dataFinal=dd/mm/aaaa (no API key).
* Daily series accept at most a 10-year window per request (HTTP 406 otherwise);
  windows are sliced to [start, start + 10y - 1 day].
* A window with no observations returns HTTP 404 {"erro": {... "Value(s) not found"}}.
* Rows are only business days: [{"data": "dd/mm/aaaa", "valor": "5.7446"}], value as string.
* An aggressive client gets a WAF page (HTTP 200, text/html "Requisicao invalida");
  it is retried with backoff and requests are paced. A 200 with truncated/invalid JSON is
  retried the same way; a 404 that is not JSON (CDN error page) fails fast.

Usage:
    python -m ingestion.bcb_sgs --series 1 10813 --start 1984-01-01   # full backfill
    python -m ingestion.bcb_sgs --series 1                            # incremental
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import requests
from dateutil.relativedelta import relativedelta

from ingestion.common import (
    BRONZE_DIR,
    PROJECT_ROOT,
    DEFAULT_DB_PATH,
    HttpResponse,
    connect_db,
    get_with_retry,
    make_session,
    setup_logging,
    write_immutable_json,
)

logger = logging.getLogger("ingestion.bcb_sgs")

BASE_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
SOURCE = "bcb_sgs"
MAX_WINDOW_YEARS = 10
DEFAULT_HISTORY_START = date(1980, 1, 1)  # before any series of interest; empty windows are cheap
DEFAULT_LOOKBACK_DAYS = 7
REQUEST_PAUSE_S = 3.0  # BCB WAF bans bursty clients for tens of minutes
BR_TZ = ZoneInfo("America/Sao_Paulo")
API_DATE_FMT = "%d/%m/%Y"

# Small catalog for logging/docs; any SGS code works.
SERIES_CATALOG: dict[int, str] = {
    1: "USD/BRL PTAX - sell (venda), R$/US$, daily",
    10813: "USD/BRL - buy (compra), R$/US$, daily",
}

TABLE = "bronze.bcb_sgs"
DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {TABLE} (
    series_code  INTEGER   NOT NULL,
    date         DATE      NOT NULL,
    value        DOUBLE    NOT NULL,
    value_raw    VARCHAR   NOT NULL,
    source_file  VARCHAR   NOT NULL,
    loaded_at    TIMESTAMP NOT NULL,  -- UTC; last time this row was inserted or its value changed
    PRIMARY KEY (series_code, date)
);
"""


@dataclass(frozen=True)
class Window:
    """Inclusive date window for one API request."""

    start: date
    end: date


@dataclass(frozen=True)
class LoadStats:
    """Outcome of one series run."""

    series_code: int
    windows: int
    fetched: int  # raw records returned by the API (sum over windows)
    duplicates: int  # records dropped by the in-window dedupe on (series_code, date)
    inserted: int
    updated: int
    unchanged: int


def split_windows(start: date, end: date, years: int = MAX_WINDOW_YEARS) -> list[Window]:
    """Slice [start, end] into consecutive windows no longer than `years` (inclusive)."""
    if start > end:
        return []
    windows: list[Window] = []
    cur = start
    while cur <= end:
        w_end = min(cur + relativedelta(years=years) - timedelta(days=1), end)
        windows.append(Window(cur, w_end))
        cur = w_end + timedelta(days=1)
    return windows


def build_params(window: Window) -> dict[str, str]:
    """Query parameters for one window."""
    return {
        "formato": "json",
        "dataInicial": window.start.strftime(API_DATE_FMT),
        "dataFinal": window.end.strftime(API_DATE_FMT),
    }


def fetch_window(session: requests.Session, code: int, window: Window) -> tuple[HttpResponse, list[dict[str, Any]]]:
    """Fetch one window; a 404 'not found' means no observations and yields [].

    get_with_retry guarantees a parseable JSON body here (bad 200 bodies are retried,
    non-JSON 404 pages raise HttpError), so resp.json() cannot fail; it returns the body
    get_with_retry already decoded (cached), so the payload is parsed once per window.
    """
    resp = get_with_retry(
        session, BASE_URL.format(code=code), build_params(window), ok_status=frozenset({200, 404})
    )
    body = resp.json()
    if resp.status == 404:
        if "not found" not in str(body).lower():
            raise RuntimeError(f"unexpected 404 body for series {code}: {str(body)[:200]}")
        return resp, []
    if not isinstance(body, list):
        raise RuntimeError(f"unexpected payload for series {code}: {str(body)[:200]}")
    return resp, body


def parse_record(code: int, rec: dict[str, Any]) -> tuple[int, date, float, str]:
    """Validate and type one raw SGS record.

    Raises KeyError (missing field), ValueError (bad date/number, non-finite value) or
    TypeError (null value, non-string date, record that is not a dict).
    """
    raw_date, raw_value = rec["data"], rec["valor"]
    obs_date = datetime.strptime(raw_date, API_DATE_FMT).date()
    value = float(raw_value)
    if not math.isfinite(value):  # float() happily accepts "NaN", "inf", "-Infinity"
        raise ValueError(f"non-finite value {raw_value!r}")
    return code, obs_date, value, str(raw_value)


def parse_records(
    code: int, records: list[dict[str, Any]], window: Window | None = None
) -> list[tuple[int, date, float, str]]:
    """Validate and type raw SGS records -> (series_code, date, value, value_raw).

    Any bad record fails the whole window loudly, re-raising the same exception type with
    the series code, window and offending record (SGS payloads carry no secrets).
    """
    rows = []
    for idx, rec in enumerate(records):
        try:
            rows.append(parse_record(code, rec))
        except (KeyError, ValueError, TypeError) as exc:
            where = f"{window.start}..{window.end}" if window else "?"
            # Both parts are bounded: strptime/float errors echo the full raw value.
            msg = (f"series {code} window {where}: bad record #{idx} {str(rec)[:200]} "
                   f"({type(exc).__name__}: {str(exc)[:200]})")
            base = next(t for t in (KeyError, TypeError, ValueError) if isinstance(exc, t))
            raise base(msg) from exc
    return rows


def bronze_path(code: int, window: Window, run_ts: datetime) -> Path:
    """Immutable bronze file path for one request of one run."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    name = f"{stamp}_{window.start:%Y%m%d}_{window.end:%Y%m%d}.json"
    return BRONZE_DIR / SOURCE / f"serie={code}" / name


def persist_bronze(code: int, window: Window, run_ts: datetime, resp: HttpResponse, records: list[dict[str, Any]]) -> Path:
    """Write the original response plus ingestion metadata to bronze."""
    path = bronze_path(code, window, run_ts)
    payload = {
        "metadata": {
            "source": SOURCE,
            "series_code": code,
            "series_name": SERIES_CATALOG.get(code),
            "ingested_at_utc": run_ts.isoformat(),
            "url": resp.url,
            "http_status": resp.status,
            "window_start": window.start.isoformat(),
            "window_end": window.end.isoformat(),
            "record_count": len(records),
        },
        "response": resp.json(),
    }
    write_immutable_json(path, payload)
    return path


def ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/table if missing."""
    con.execute(DDL)


def last_loaded_date(con: duckdb.DuckDBPyConnection, code: int) -> date | None:
    """Most recent observation date already loaded for the series."""
    # fetchall(), not fetchone(): it fully consumes the result, so a later con.register()
    # cannot hit DuckDB 2.x's ResourceInUseException over a pending result (see upsert).
    rows = con.execute(f"SELECT max(date) FROM {TABLE} WHERE series_code = ?", [code]).fetchall()
    return rows[0][0] if rows else None


def resolve_start(con: duckdb.DuckDBPyConnection, code: int, start: date | None, lookback_days: int) -> date:
    """Explicit --start wins; otherwise last loaded date minus lookback, or full history."""
    if start is not None:
        return start
    last = last_loaded_date(con, code)
    if last is None:
        return DEFAULT_HISTORY_START
    return last - timedelta(days=lookback_days)


def upsert(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> tuple[int, int, int]:
    """Idempotent upsert on (series_code, date). Returns (inserted, updated, unchanged).

    DuckDB 2.x: con.register() raises ResourceInUseException while a previous execute()
    result on this connection is not fully consumed (e.g. after a fetchone()). Callers
    should run it right after another execute() (load_frame's BEGIN closes any pending
    result) and this module only reads results with fetchall().
    """
    if frame.empty:
        return 0, 0, 0
    con.register("incoming", frame)
    try:
        [(inserted, updated)] = con.execute(
            f"""
            SELECT count(*) FILTER (WHERE t.date IS NULL),
                   count(*) FILTER (WHERE t.date IS NOT NULL AND t.value_raw <> i.value_raw)
            FROM incoming i
            LEFT JOIN {TABLE} t USING (series_code, date)
            """
        ).fetchall()
        con.execute(
            f"""
            INSERT INTO {TABLE}
            SELECT series_code, date, value, value_raw, source_file, loaded_at FROM incoming
            ON CONFLICT (series_code, date) DO UPDATE SET
                value = EXCLUDED.value,
                value_raw = EXCLUDED.value_raw,
                source_file = EXCLUDED.source_file,
                loaded_at = EXCLUDED.loaded_at
            WHERE value_raw <> EXCLUDED.value_raw
            """
        )
    finally:
        con.unregister("incoming")
    return inserted, updated, len(frame) - inserted - updated


def build_frame(path: Path, rows: list[tuple[int, date, float, str]], run_ts: datetime) -> pd.DataFrame:
    """Rows of one bronze file -> frame ready for upsert, deduped on the natural key (last wins)."""
    frame = pd.DataFrame(rows, columns=["series_code", "date", "value", "value_raw"])
    frame = frame.drop_duplicates(["series_code", "date"], keep="last")
    frame["source_file"] = path.relative_to(PROJECT_ROOT).as_posix()
    frame["loaded_at"] = run_ts.replace(tzinfo=None)
    return frame


def load_frame(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> tuple[int, int, int]:
    """Upsert one frame in its own transaction."""
    # BEGIN must stay before upsert(): as a fresh execute() it also closes any pending
    # result, which DuckDB 2.x requires before con.register().
    con.execute("BEGIN TRANSACTION")
    try:
        counts = upsert(con, frame)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return counts


def ingest_series(
    con: duckdb.DuckDBPyConnection,
    session: requests.Session,
    code: int,
    start: date | None,
    end: date,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> LoadStats:
    """Fetch, persist bronze and upsert one series for [start, end].

    Windows are processed oldest-first and each is committed on its own, so an interrupted
    backfill resumes from the last committed date on the next incremental run.
    """
    run_ts = datetime.now(timezone.utc)
    eff_start = resolve_start(con, code, start, lookback_days)
    windows = split_windows(eff_start, end)
    logger.info("series %d (%s): %s..%s in %d window(s)", code, SERIES_CATALOG.get(code, "?"), eff_start, end, len(windows))
    fetched = duplicates = inserted = updated = unchanged = 0
    for i, window in enumerate(windows):
        if i:
            time.sleep(REQUEST_PAUSE_S)
        resp, records = fetch_window(session, code, window)
        path = persist_bronze(code, window, run_ts, resp, records)
        frame = build_frame(path, parse_records(code, records, window), run_ts)
        dup = len(records) - len(frame)
        ins, upd, unch = load_frame(con, frame)
        logger.info("series %d window %s..%s: %d records, %d dup dropped (ins=%d upd=%d same=%d) -> %s",
                    code, window.start, window.end, len(records), dup, ins, upd, unch, path.name)
        fetched, duplicates = fetched + len(records), duplicates + dup
        inserted, updated, unchanged = inserted + ins, updated + upd, unchanged + unch
    # Invariant: fetched == duplicates + inserted + updated + unchanged.
    stats = LoadStats(code, len(windows), fetched, duplicates, inserted, updated, unchanged)
    logger.info("series %d done: %s", code, stats)
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest BCB SGS series into bronze (JSON + DuckDB).")
    p.add_argument("--series", type=int, nargs="+", default=[1], help="SGS series codes (default: 1)")
    p.add_argument("--start", type=date.fromisoformat, default=None,
                   help="YYYY-MM-DD; default = last loaded date - lookback, or full history")
    p.add_argument("--end", type=date.fromisoformat, default=None, help="YYYY-MM-DD; default = today (BRT)")
    p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    end = args.end or datetime.now(BR_TZ).date()
    session = make_session()
    with connect_db(args.db) as con:
        ensure_table(con)
        results = [ingest_series(con, session, code, args.start, end, args.lookback_days) for code in args.series]
    for s in results:
        print(f"series={s.series_code} windows={s.windows} fetched={s.fetched} duplicates={s.duplicates} "
              f"inserted={s.inserted} updated={s.updated} unchanged={s.unchanged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
