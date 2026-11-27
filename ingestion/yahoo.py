"""Yahoo Finance prices via yfinance -> bronze JSON + DuckDB.

* Daily bars (interval 1d) for the tickers in DAILY_TICKERS -> bronze.yahoo, key (ticker, date).
* Hourly bars (interval 1h) for INTRADAY_TICKERS (USD/BRL, to compare with the PTAX
  fixing windows) -> bronze.yahoo_intraday, key (ticker, interval, ts_utc).

Key facts (see ingestion/README.md):
* No API key. yfinance scrapes Yahoo's chart endpoint; it is unofficial and can break.
* 1h history is limited to the last 730 days (older ranges -> error "must be within the
  last 730 days"); the backfill starts at today - INTRADAY_MAX_DAYS.
* The bar of the current day/hour is partial and can carry Open/High/Low = 0 (seen on ^BVSP);
  it is stored as received and corrected by the next run's lookback re-read.
* FX and index tickers have Volume = 0 always.
* Bronze keeps the DataFrame returned by yfinance serialized as records (it does not expose
  the raw HTTP body), plus the yfinance version, request parameters and history metadata.

Usage:
    python -m ingestion.yahoo                     # daily + intraday, incremental
    python -m ingestion.yahoo --skip-intraday --tickers EWZ
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError

from ingestion.bronze_upsert import UpsertCounts, stamp_frame, upsert_frame
from ingestion.common import (
    BRONZE_DIR,
    DEFAULT_DB_PATH,
    RetryPolicy,
    connect_db,
    setup_logging,
    today_br,
    write_immutable_json,
)

logger = logging.getLogger("ingestion.yahoo")

# Process-wide yfinance setting, applied once at import: raise errors instead of logging
# them and returning an empty frame (fetch_history needs the exception to decide on retry).
yf.config.debug.hide_exceptions = False

SOURCE = "yahoo"
DAILY_LOOKBACK_DAYS = 10
INTRADAY_LOOKBACK_DAYS = 3
INTRADAY_MAX_DAYS = 729  # Yahoo serves 1h bars for the last 730 days only
REQUEST_PAUSE_S = 2.0
RETRY = RetryPolicy(attempts=4, base_delay_s=5.0, max_delay_s=60.0)

DAILY_TICKERS: dict[str, str] = {
    "USDBRL=X": "USD/BRL spot (Yahoo/ICE composite, London-day bars), BRL per USD",
    "^BVSP": "Ibovespa index (B3), points",
    "EWZ": "iShares MSCI Brazil ETF (NYSE Arca), USD",
    "DX-Y.NYB": "ICE US Dollar Index (DXY, 6-currency), index",
    "^VIX": "Cboe Volatility Index (VIX), index points",
    "BZ=F": "ICE Brent crude oil futures, front month (continuous, rolls monthly), USD per barrel",
    "^TNX": "Cboe 10-year US Treasury yield index, percent",
}
INTRADAY_TICKERS: dict[str, str] = {"USDBRL=X": DAILY_TICKERS["USDBRL=X"]}
INTRADAY_INTERVAL = "1h"

PRICE_COLS = ["open", "high", "low", "close", "adj_close", "volume"]
_RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
           "Adj Close": "adj_close", "Volume": "volume"}

DAILY_TABLE = "bronze.yahoo"
DAILY_KEY = ["ticker", "date"]
DAILY_COLUMNS = DAILY_KEY + PRICE_COLS + ["currency", "exchange_tz", "record_raw", "source_file", "loaded_at"]
INTRADAY_TABLE = "bronze.yahoo_intraday"
INTRADAY_KEY = ["ticker", "interval", "ts_utc"]
INTRADAY_COLUMNS = INTRADAY_KEY + ["date_local"] + PRICE_COLS + ["currency", "exchange_tz", "record_raw",
                                                                 "source_file", "loaded_at"]
_PRICE_DDL = """
    open         DOUBLE,
    high         DOUBLE,
    low          DOUBLE,
    close        DOUBLE,
    adj_close    DOUBLE,
    volume       BIGINT,
    currency     VARCHAR,
    exchange_tz  VARCHAR   NOT NULL,
    record_raw   VARCHAR   NOT NULL,  -- canonical JSON of the bar (change detection)
    source_file  VARCHAR   NOT NULL,
    loaded_at    TIMESTAMP NOT NULL,  -- UTC; last insert or change of record_raw
"""
DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {DAILY_TABLE} (
    ticker       VARCHAR   NOT NULL,
    date         DATE      NOT NULL,  -- bar date in the exchange time zone
    {_PRICE_DDL}
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS {INTRADAY_TABLE} (
    ticker       VARCHAR   NOT NULL,
    interval     VARCHAR   NOT NULL,
    ts_utc       TIMESTAMP NOT NULL,  -- bar start, UTC
    date_local   DATE      NOT NULL,  -- bar date in the exchange time zone
    {_PRICE_DDL}
    PRIMARY KEY (ticker, interval, ts_utc)
);
"""


@dataclass(frozen=True)
class TickerStats:
    """Outcome of one ticker/interval run. fetched = duplicates + inserted + updated + unchanged."""

    ticker: str
    interval: str
    fetched: int
    duplicates: int
    counts: UpsertCounts


def _json_safe(value: Any) -> Any:
    """Keep only JSON-serializable scalars/lists from yfinance metadata."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list) and all(isinstance(v, (str, int, float, bool)) for v in value):
        return value
    return None


_HTTP_STATUS_TEXT = re.compile(r"\bHTTP Error (\d{3})\b")


def http_status(exc: BaseException) -> int | None:
    """HTTP status carried by an exception raised inside yfinance, or None.

    Structured attributes first: `exc.response.status_code` (requests/curl_cffi HTTPError,
    which yfinance's raise_for_status() raises), then `exc.status_code`/`exc.status`/`exc.code`
    (urllib.error.HTTPError and friends). Fallback, documented as best effort: parse
    "HTTP Error NNN" from the message, the text yfinance/urllib use when no structured
    status survives (e.g. errors re-raised as plain Exception).
    """
    response = getattr(exc, "response", None)
    candidates = [getattr(response, "status_code", None), getattr(exc, "status_code", None),
                  getattr(exc, "status", None), getattr(exc, "code", None)]
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    match = _HTTP_STATUS_TEXT.search(str(exc))
    return int(match.group(1)) if match else None


def fetch_history(ticker: str, interval: str, start: date | None, end: date) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download bars with retry; start None = full history ('max'). `end` is inclusive."""
    kwargs: dict[str, Any] = {"interval": interval, "auto_adjust": False, "actions": False}
    if start is None:
        kwargs["period"] = "max"
    else:
        kwargs["start"], kwargs["end"] = start.isoformat(), (end + timedelta(days=1)).isoformat()
    last_error = "unknown"
    for attempt in range(1, RETRY.attempts + 1):
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(**kwargs)
            meta = {k: _json_safe(v) for k, v in (tk.history_metadata or {}).items()}
            return hist, {"request": dict(kwargs),
                          "history_metadata": {k: v for k, v in meta.items() if v is not None}}
        except Exception as exc:  # yfinance raises assorted types (YFException, HTTP, JSON)
            last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            if isinstance(exc, YFPricesMissingError) or http_status(exc) == 404:
                break  # deterministic: range out of Yahoo's limits, no bars, or unknown symbol
        if attempt < RETRY.attempts:
            wait = RETRY.delay(attempt)
            logger.warning("%s %s failed (%s), attempt %d/%d, retrying in %.1fs",
                           ticker, interval, last_error, attempt, RETRY.attempts, wait)
            time.sleep(wait)
    raise RuntimeError(f"yfinance {ticker} {interval} failed: {last_error}")


def frame_to_records(hist: pd.DataFrame) -> list[dict[str, Any]]:
    """yfinance DataFrame -> JSON records with ISO timestamps (tz offset kept)."""
    out = []
    for ts, row in hist.iterrows():
        rec: dict[str, Any] = {"ts": ts.isoformat()}
        for src, dst in _RENAME.items():
            v = row.get(src)
            rec[dst] = None if v is None or (isinstance(v, float) and math.isnan(v)) else (
                int(v) if dst == "volume" else float(v))
        out.append(rec)
    return out


def _opt_finite(v: Any) -> float | None:
    """None/finite float passthrough; rejects inf."""
    if v is None:
        return None
    if not math.isfinite(v):
        raise ValueError(f"non-finite price {v!r}")
    return float(v)


def parse_record(ticker: str, rec: dict[str, Any], tz: str, currency: str | None) -> dict[str, Any]:
    """Validate and type one bar record (common columns for daily and intraday)."""
    ts = pd.Timestamp(rec["ts"])
    if ts.tzinfo is None:
        raise ValueError(f"naive timestamp {rec['ts']!r}")
    row = {
        "ticker": ticker,
        "ts_utc": ts.tz_convert("UTC").tz_localize(None).to_pydatetime(),
        "date_local": ts.tz_convert(tz).date(),
        "currency": currency,
        "exchange_tz": tz,
        "record_raw": json.dumps(rec, sort_keys=True),
    }
    for c in PRICE_COLS:
        row[c] = rec.get(c) if c == "volume" else _opt_finite(rec.get(c))
    return row


def bronze_path(ticker: str, interval: str, start: date | None, end: date, run_ts: datetime) -> Path:
    """Immutable bronze file path for one download."""
    stamp = run_ts.strftime("%Y%m%dT%H%M%S%fZ")
    safe = ticker.replace("^", "IDX_").replace("=", "_").replace(".", "_")
    start_tag = start.strftime("%Y%m%d") if start else "max"
    return BRONZE_DIR / SOURCE / f"interval={interval}" / f"ticker={safe}" / f"{stamp}_{start_tag}_{end:%Y%m%d}.json"


def ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/tables if missing."""
    con.execute(DDL)


def last_loaded(con: duckdb.DuckDBPyConnection, ticker: str, interval: str) -> date | None:
    """Latest bar date already loaded for the ticker/interval."""
    if interval == "1d":
        row = con.execute(f"SELECT max(date) FROM {DAILY_TABLE} WHERE ticker = ?", [ticker]).fetchall()[0]
    else:
        row = con.execute(f"SELECT max(date_local) FROM {INTRADAY_TABLE} WHERE ticker = ? AND interval = ?",
                          [ticker, interval]).fetchall()[0]
    return row[0] if row else None


def resolve_start(con: duckdb.DuckDBPyConnection, ticker: str, interval: str, today: date, full: bool) -> date | None:
    """Daily: None (= max) on empty table/--full; intraday: capped at the 730-day limit."""
    last = None if full else last_loaded(con, ticker, interval)
    if interval == "1d":
        return None if last is None else last - timedelta(days=DAILY_LOOKBACK_DAYS)
    floor = today - timedelta(days=INTRADAY_MAX_DAYS)
    return floor if last is None else max(floor, last - timedelta(days=INTRADAY_LOOKBACK_DAYS))


def ingest_ticker(con: duckdb.DuckDBPyConnection, ticker: str, interval: str, today: date,
                  full: bool = False) -> TickerStats:
    """Download, persist bronze and upsert one ticker/interval."""
    run_ts = datetime.now(timezone.utc)
    start = resolve_start(con, ticker, interval, today, full)
    hist, meta = fetch_history(ticker, interval, start, today)
    records = frame_to_records(hist)
    hmeta = meta["history_metadata"]
    tz = hmeta.get("exchangeTimezoneName") or str(hist.index.tz)
    path = bronze_path(ticker, interval, start, today, run_ts)
    write_immutable_json(path, {
        "metadata": {
            "source": SOURCE,
            "ticker": ticker,
            "interval": interval,
            "ingested_at_utc": run_ts.isoformat(),
            "client": f"yfinance {yf.__version__}",
            "window_start": start.isoformat() if start else None,
            "window_end": today.isoformat(),
            "record_count": len(records),
            **meta,
        },
        "response": records,
    })
    rows = [parse_record(ticker, r, tz, hmeta.get("currency")) for r in records]
    if interval == "1d":
        frame = pd.DataFrame(rows).rename(columns={"date_local": "date"}) if rows else pd.DataFrame(columns=DAILY_COLUMNS)
        key, cols, table = DAILY_KEY, DAILY_COLUMNS, DAILY_TABLE
    else:
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=INTRADAY_COLUMNS)
        frame["interval"] = interval
        key, cols, table = INTRADAY_KEY, INTRADAY_COLUMNS, INTRADAY_TABLE
    frame = frame.drop_duplicates(key, keep="last")
    if not frame.empty:
        frame["volume"] = frame["volume"].astype("Int64")
        frame = stamp_frame(frame, path, run_ts)[cols]
    counts = upsert_frame(con, table, frame, key, "record_raw")
    stats = TickerStats(ticker, interval, len(records), len(records) - len(frame), counts)
    logger.info("%s %s from %s: %s -> %s", ticker, interval, start or "max", stats, path.name)
    return stats


def run(con: duckdb.DuckDBPyConnection, tickers: list[str] | None = None, intraday: bool = True,
        full: bool = False, today: date | None = None) -> list[TickerStats]:
    """Ingest daily bars (and hourly bars for INTRADAY_TICKERS) sequentially."""
    ensure_tables(con)
    today = today or today_br()
    jobs = [(t, "1d") for t in (tickers or list(DAILY_TICKERS))]
    if intraday:
        jobs += [(t, INTRADAY_INTERVAL) for t in INTRADAY_TICKERS if tickers is None or t in tickers]
    results = []
    for i, (ticker, interval) in enumerate(jobs):
        if i:
            time.sleep(REQUEST_PAUSE_S)
        results.append(ingest_ticker(con, ticker, interval, today, full))
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments."""
    p = argparse.ArgumentParser(description="Ingest Yahoo Finance bars (yfinance) into bronze.")
    p.add_argument("--tickers", nargs="+", default=None, help="default: all DAILY_TICKERS")
    p.add_argument("--skip-intraday", action="store_true")
    p.add_argument("--full", action="store_true", help="re-download the full history")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    setup_logging(args.log_level)
    with connect_db(args.db) as con:
        results = run(con, args.tickers, not args.skip_intraday, args.full)
    for s in results:
        print(f"ticker={s.ticker} interval={s.interval} fetched={s.fetched} duplicates={s.duplicates} "
              f"inserted={s.counts.inserted} updated={s.counts.updated} unchanged={s.counts.unchanged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
