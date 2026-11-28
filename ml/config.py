"""Static configuration of the ML phase: paths, feature lists and backtest settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "radar.duckdb"
ML_DATA_DIR = ROOT / "data" / "ml"
RESULTS_DIR = ROOT / "ml" / "results"

SEED = 20261127
TARGET_PREFIX = "target_"
HORIZONS = (1, 5)

# Features are DISCOVERED from the gold columns at run time (ml.data.discover_features), so a renamed or new
# column in gold.features_daily is picked up without code changes. A numeric column is a feature unless it matches
# one of these patterns (fnmatch):
EXCLUDE_PATTERNS: tuple[str, ...] = (
    "target_*",                      # the targets: never features
    "date", "*_date", "*_reference",  # dates and provenance
    "*_age_days", "*_days_since_release",  # data age (provenance, not signal)
    "is_*", "*_is_*",                # flags (is_complete is a filter)
    # price levels: non-stationary, a tree would learn "which era" instead of a signal
    "ptax_*", "fx_spread", "dtwexbgs", "focus_fx_*_median",
    # PTAX bid-ask spread in bps: market microstructure (BCB rounding of the 4-decimal quotes, liquidity of the
    # fixing window), not a driver of the next-day direction. It was the top gain feature at h=5 (Phase 8.1
    # review) and read as an "explanation" of the forecast, so it is out of the model and of the explained factors.
    "fx_spread_bps",
)

# News features (Phase 4/6). Empty until there is a labelled history; see ml/news.py and ml/README.md.
NEWS_FEATURES: tuple[str, ...] = (
    "news_n_relevant", "news_dir_mean", "news_dir_weighted", "news_share_weaken",
)


@dataclass(frozen=True)
class BacktestConfig:
    """Walk-forward settings. Every choice here is fixed before looking at the test period."""

    data_start: str = "2007-01-01"
    test_start: str = "2012-01-01"
    refit_freq: str = "QS"            # pandas offset alias: "QS" quarterly, "MS" monthly
    rolling_years: int = 5            # sensitivity: rolling window length
    min_train_rows: int = 1000
    inner_val_years: int = 2          # inner temporal validation (inside train only), split in 1-year folds
    cost_bps: float = 3.0             # one-way cost per unit of position change
    cost_grid_bps: tuple[float, ...] = (0.0, 3.0, 5.0)
    n_boot: int = 1000
    block_len: int = 20               # business days per bootstrap block (~1 month)
    perm_repeats: int = 3
    seed: int = SEED
    exclude_extra: tuple[str, ...] = ()   # extra fnmatch patterns, e.g. ("brent_*",) for a robustness run
    features: tuple[str, ...] | None = None  # None = discover from gold; set explicitly to pin a list
