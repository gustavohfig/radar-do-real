"""Run every bronze ingestion in sequence (entry point for the daily GitHub Actions job).

Order: BCB SGS (one series at a time, paused, because of the BCB WAF; a failing series is
logged and the next one still runs) -> BCB Focus -> FRED -> Yahoo. A failing source is
logged and the next one still runs; the exit code is 1 if any source failed, so CI marks
the run red without losing the sources that worked.

Usage:
    python -m ingestion.run_all
    python -m ingestion.run_all --only fred yahoo
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Callable

import duckdb

from ingestion import bcb_focus, bcb_sgs, fred, yahoo
from ingestion.common import DEFAULT_DB_PATH, connect_db, make_session, setup_logging, today_br

logger = logging.getLogger("ingestion.run_all")

# SGS series used by the project (bcb_sgs.py is generic; this is the catalog of what we load).
SGS_SERIES: dict[int, str] = {
    1: "USD/BRL PTAX sell (R$/US$), business days",
    10813: "USD/BRL buy (R$/US$), business days",
    432: "Selic target (% p.a.), calendar days, includes dates up to the next Copom meeting",
    11: "Selic effective daily rate (% per day), business days",
    1178: "Selic effective annualized, base 252 (% p.a.), business days",
    12: "CDI daily rate (% per day), business days",
    433: "IPCA monthly change (%), dated on the 1st of the reference month",
    13621: "International reserves, total (US$ million), daily, business days",
}
SGS_PAUSE_S = 20.0  # between series: keeps us far from the BCB WAF burst threshold
# After a failed series: the likely cause is the BCB WAF ban, which lasts tens of minutes;
# a longer pause gives the next series a better chance instead of hammering the ban.
SGS_PAUSE_AFTER_FAILURE_S = 120.0


class SgsSeriesFailed(RuntimeError):
    """One or more SGS series failed (the others were still loaded)."""


def run_sgs(con: duckdb.DuckDBPyConnection) -> None:
    """All catalog SGS series, incremental, one at a time with a pause.

    Failures are isolated per series: each one is logged and the next series still runs
    (after a longer pause). If any failed, SgsSeriesFailed is raised at the end so main()
    marks the bcb_sgs source as failed and the exit code is 1.
    """
    bcb_sgs.ensure_table(con)
    session = make_session()
    end = today_br()
    failed: list[int] = []
    previous_failed = False
    for i, code in enumerate(SGS_SERIES):
        if i:
            time.sleep(SGS_PAUSE_AFTER_FAILURE_S if previous_failed else SGS_PAUSE_S)
        try:
            bcb_sgs.ingest_series(con, session, code, None, end)
            previous_failed = False
        except Exception:  # isolate: one bad series must not abort the others
            logger.exception("SGS series %d FAILED; continuing with the next series", code)
            failed.append(code)
            previous_failed = True
    if failed:
        raise SgsSeriesFailed(f"SGS series failed: {failed} (of {list(SGS_SERIES)})")


SOURCES: dict[str, Callable[[duckdb.DuckDBPyConnection], object]] = {
    "bcb_sgs": run_sgs,
    "bcb_focus": lambda con: bcb_focus.run(con, sorted(bcb_focus.DATASETS)),
    "fred": lambda con: fred.run(con, list(fred.SERIES_CATALOG)),
    "yahoo": lambda con: yahoo.run(con),
}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Run all bronze ingestions in sequence.")
    p.add_argument("--only", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    setup_logging(args.log_level)
    failed: list[str] = []
    with connect_db(args.db) as con:
        for name in args.only:
            t0 = time.monotonic()
            try:
                SOURCES[name](con)
                logger.info("source %s ok in %.0fs", name, time.monotonic() - t0)
            except Exception:  # keep going; report at the end
                logger.exception("source %s FAILED after %.0fs", name, time.monotonic() - t0)
                failed.append(name)
    print(f"sources ok={[s for s in args.only if s not in failed]} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
