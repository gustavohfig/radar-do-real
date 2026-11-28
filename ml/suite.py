"""One command for the whole Phase 7 evidence: re-extract the gold, main backtest and the robustness checks.

    .venv/Scripts/python.exe -m ml.suite            # --refresh + main + sem_brent + sem_vix + sem_fred_diario
    .venv/Scripts/python.exe -m ml.suite --no-refresh --only sem_fred_diario
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace

from ml.backtest import run_backtest
from ml.config import BacktestConfig
from ml.data import extract_gold

# Robustness runs: drop groups of features whose availability rules were (or are) under review in the gold.
CHECKS: dict[str, tuple[str, ...]] = {
    "": (),                                                     # main run
    "sem_brent": ("brent_*",),
    "sem_vix": ("vix", "vix_*"),
    "sem_fred_diario": ("dff", "dgs2", "dgs10", "vix", "vix_*", "us_slope_*", "diff_*_dff", "diff_*_dgs2"),
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Re-extract gold and run the backtest suite")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="subset of: main " + " ".join(k for k in CHECKS if k))
    ap.add_argument("--note", action="append", default=[], help="caveat printed in every report (repeatable)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.no_refresh:
        extract_gold()
    for tag, excl in CHECKS.items():
        if args.only is not None and (tag or "main") not in args.only:
            continue
        t0 = time.perf_counter()
        cfg = replace(BacktestConfig(), exclude_extra=excl)
        run_backtest([1, 5], cfg, tag=tag, notes=args.note)
        print(f"[{tag or 'main'}] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
