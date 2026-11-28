"""Run every bronze ingestion in sequence (entry point for the daily GitHub Actions job).

Order: BCB SGS (one series at a time, paused, because of the BCB WAF; a failing series is
logged and the next one still runs) -> BCB Focus -> FRED -> FRED first releases (ALFRED) ->
FRED first sightings (scan of the FRED bronze files just written) -> Yahoo -> Google News RSS ->
GDELT. GDELT is last because its API answers HTTP 429 to most requests: the step runs under
a wall-clock budget (--gdelt-max-minutes, default 20, retries included) and holds the
DuckDB file meanwhile. GDELT throttling or a spent budget is only a WARNING (exit code
unchanged; the next day re-reads what was missed from the fetch log); real GDELT errors
(query refused, bad payload, database) still fail the source. In the daily CI it can also
run as a separate step (`--only news_gdelt`) or be left out by listing the other sources in
--only. A failing source is
logged and the next one still runs; the exit code is 1 if any source failed, so CI marks
the run red without losing the sources that worked.

Usage:
    python -m ingestion.run_all
    python -m ingestion.run_all --only fred yahoo
    python -m ingestion.run_all --only bcb_sgs bcb_focus fred fred_first_release fred_first_seen yahoo news_google_rss   # all but GDELT
    python -m ingestion.run_all --only news_gdelt --gdelt-max-minutes 10
"""

from __future__ import annotations

import argparse
import logging
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Callable

import duckdb

from ingestion import (bcb_focus, bcb_sgs, fred, fred_first_release, fred_first_seen, news_gdelt,
                       news_google_rss, yahoo)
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


def _budget_minutes(minutes: float | None) -> float | None:
    """CLI convention: 0 or a negative value = unlimited (None)."""
    return minutes if minutes and minutes > 0 else None


def gdelt_budget(minutes: float | None) -> AbstractContextManager[object]:
    """The wall-clock budget main() opens around the news_gdelt source (--gdelt-max-minutes).

    It is news_gdelt's own scoped budget (a ContextVar reset when the block ends), so no
    module state of run_all changes and the sources keep the `(con)` signature."""
    return news_gdelt.time_budget(_budget_minutes(minutes))


def run_gdelt(con: duckdb.DuckDBPyConnection, max_minutes: float | None = None) -> None:
    """GDELT daily tone/volume timelines, then incremental article lists, under ONE budget.

    Budget: `max_minutes` when given (0 = unlimited); else the budget already open by the
    caller (main() wraps this source in `gdelt_budget(--gdelt-max-minutes)`); else
    news_gdelt.DEFAULT_MAX_MINUTES. Inside it, the timelines leave
    news_gdelt.ARTICLES_RESERVE_SHARE of the budget to the articles (news_gdelt.timeline_deadline).
    Both steps always run (the second one stops at once if the budget is already spent).
    Failures are isolated per query inside news_gdelt (what worked is committed). Throttling
    (QueryFailures.throttled) and a spent budget are logged as warnings only; real errors
    of either step (including e.g. a DuckDB error) are re-raised so main() marks the source
    as failed.
    """
    errors: list[str] = []
    if max_minutes is not None:
        budget: AbstractContextManager[object] = gdelt_budget(max_minutes)
    elif news_gdelt.active_budget() is not None:
        budget = nullcontext()  # keep the caller's budget
    else:
        budget = gdelt_budget(news_gdelt.DEFAULT_MAX_MINUTES)
    with budget:
        for name, step in (("timelines", lambda: news_gdelt.run_timelines(con)),
                           ("articles", lambda: news_gdelt.run(con))):
            try:
                step()
            except news_gdelt.QueryFailures as exc:
                if exc.throttled:
                    logger.warning("GDELT %s throttled (not an error, re-read next run): %s",
                                   name, sorted(exc.throttled))
                if exc.real:
                    logger.error("GDELT %s failed: %s", name, exc.real)
                    errors.append(str(news_gdelt.QueryFailures(exc.real)))
            except Exception as exc:  # e.g. DuckDB error outside the per-query loops
                logger.exception("GDELT %s FAILED", name)
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("; ".join(errors))


SOURCES: dict[str, Callable[[duckdb.DuckDBPyConnection], object]] = {
    "bcb_sgs": run_sgs,
    "bcb_focus": lambda con: bcb_focus.run(con, sorted(bcb_focus.DATASETS)),
    "fred": lambda con: fred.run(con, list(fred.SERIES_CATALOG)),
    "fred_first_release": lambda con: fred_first_release.run(con),  # ALFRED 1st vintages (per-series isolated)
    "fred_first_seen": lambda con: fred_first_seen.run(con),  # after fred: scans its bronze JSON files
    "yahoo": lambda con: yahoo.run(con),
    "news_google_rss": lambda con: news_google_rss.run(con),
    "news_gdelt": run_gdelt,  # keep last (throttled API, see module docstring)
}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Run all bronze ingestions in sequence.")
    p.add_argument("--only", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--gdelt-max-minutes", type=float, default=news_gdelt.DEFAULT_MAX_MINUTES,
                   help="wall-clock budget of the news_gdelt source, retries included (0 = unlimited)")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    setup_logging(args.log_level)
    failed: list[str] = []
    with connect_db(args.db) as con:
        for name in args.only:
            t0 = time.monotonic()
            # the GDELT budget starts when its source starts (not at the start of run_all)
            budget = gdelt_budget(args.gdelt_max_minutes) if name == "news_gdelt" else nullcontext()
            try:
                with budget:
                    SOURCES[name](con)
                logger.info("source %s ok in %.0fs", name, time.monotonic() - t0)
            except Exception:  # keep going; report at the end
                logger.exception("source %s FAILED after %.0fs", name, time.monotonic() - t0)
                failed.append(name)
    print(f"sources ok={[s for s in args.only if s not in failed]} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
