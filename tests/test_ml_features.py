"""Feature discovery and dataset contract: no target, date, flag or price level can become a feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.config import BacktestConfig, NEWS_FEATURES
from ml.data import build_dataset, check_features, discover_features, resolve_features
from tests.ml_fakes import synthetic_gold


def test_discover_excludes_targets_dates_flags_levels_and_provenance() -> None:
    gold = synthetic_gold(300)
    gold["target_ret_21d"] = 0.0          # a NEW target column added by the DE must not leak in
    gold["dff_days_since_release"] = 1
    gold["focus_fx_eoy_median"] = 5.5
    gold["dtwexbgs"] = 120.0
    feats = discover_features(gold)
    assert set(feats) == {"fx_ret_1d", "fx_ret_5d", "feat_a", "feat_b", "selic_target", "day_of_week"}
    assert not [f for f in feats if f.startswith("target_")]


def test_discover_skips_news_unless_ablation_and_honours_exclude_extra() -> None:
    gold = synthetic_gold(300)
    for c in NEWS_FEATURES:
        gold[c] = 0.0
    assert not set(NEWS_FEATURES) & set(discover_features(gold))
    assert set(NEWS_FEATURES) <= set(discover_features(gold, include_news=True))
    assert "feat_b" not in discover_features(gold, exclude_extra=("feat_*",))


def test_check_features_rejects_target_and_missing() -> None:
    gold = synthetic_gold(100)
    with pytest.raises(ValueError, match="target"):
        check_features(["feat_a", "target_ret_1d"], gold.columns)
    with pytest.raises(KeyError):
        check_features(["nope"], gold.columns)


def test_pinned_features_cannot_smuggle_a_target() -> None:
    gold = synthetic_gold(100)
    cfg = BacktestConfig(features=("feat_a", "target_up_1d"))
    with pytest.raises(ValueError):
        resolve_features(cfg, gold)
    with pytest.raises(ValueError):
        build_dataset(gold, 1, ("feat_a", "target_ret_5d"), "2005-01-01")


def test_build_dataset_filters_incomplete_and_unknown_targets() -> None:
    gold = synthetic_gold(200)
    gold.loc[10, "is_complete"] = False
    ds = build_dataset(gold, 5, ("feat_a",), "2005-01-01")
    assert gold.loc[10, "date"] not in set(ds["date"])
    assert ds["y"].notna().all() and len(ds) == 200 - 1 - 5
    assert np.array_equal(ds["y"].to_numpy(), (ds["ret"] > 0).astype(float).to_numpy())
    full = build_dataset(gold, 5, ("feat_a",), "2005-01-01", require_target=False)
    assert full["date"].iloc[-1] == gold["date"].iloc[-1]


def test_build_dataset_rejects_inconsistent_target_contract() -> None:
    gold = synthetic_gold(100)
    gold.loc[3, "target_up_1d"] = not bool(gold.loc[3, "target_up_1d"])
    with pytest.raises(ValueError, match="target_up"):
        build_dataset(gold, 1, ("feat_a",), "2005-01-01")


def test_real_extract_has_no_target_feature_if_present() -> None:
    """Read-only check on the real parquet extract (skipped when absent)."""
    from ml.config import ML_DATA_DIR
    path = ML_DATA_DIR / "features_daily.parquet"
    if not path.exists():
        pytest.skip("no local extract")
    gold = pd.read_parquet(path)
    feats = discover_features(gold)
    assert feats and not [f for f in feats if f.startswith("target_") or f.endswith("_date") or f.startswith("is_")]
    assert not [f for f in feats if f.startswith("ptax_")]
