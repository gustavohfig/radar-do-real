"""Walk-forward splits: purge of overlapping targets, temporal order, inner folds and the runner (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.data import build_dataset
from ml.splits import inner_folds, purged_train_mask, walk_forward_folds
from ml.walk_forward import run_walk_forward
from tests.ml_fakes import synthetic_gold

FEATS = ("feat_a", "feat_b")


def _ds(h: int, n: int = 900) -> pd.DataFrame:
    return build_dataset(synthetic_gold(n), h, FEATS, "2005-01-01")


@pytest.mark.parametrize("h", [1, 5])
def test_purged_mask_drops_exactly_h_rows_before_cutoff(h: int) -> None:
    ds = _ds(h)
    cutoff = ds["date"].iloc[500]
    mask = purged_train_mask(ds["date"], ds["target_date"], cutoff)
    kept = np.flatnonzero(mask)
    assert kept.max() == 500 - h - 1 + 0  # rows 500-h .. 499 have target_date >= cutoff
    assert (ds["target_date"].iloc[kept] < cutoff).all()
    assert len(kept) == 500 - h


def test_purged_mask_rolling_window() -> None:
    ds = _ds(1)
    cutoff, wstart = ds["date"].iloc[600], ds["date"].iloc[300]
    kept = np.flatnonzero(purged_train_mask(ds["date"], ds["target_date"], cutoff, wstart))
    assert kept.min() == 300 and kept.max() == 598


@pytest.mark.parametrize("h", [1, 5])
@pytest.mark.parametrize("window", ["expanding", "rolling"])
def test_walk_forward_folds_have_no_target_overlap(h: int, window: str) -> None:
    ds = _ds(h)
    folds = walk_forward_folds(ds, "2006-01-01", "QS", window, rolling_years=1, min_train_rows=200)
    assert len(folds) >= 5
    seen_test = set()
    for f in folds:
        cutoff = ds["date"].iloc[f.test_idx[0]]
        assert ds["target_date"].iloc[f.train_idx].max() < cutoff
        assert f.test_idx[0] - f.train_idx[-1] - 1 == h          # purge applied: exactly h rows
        assert not seen_test & set(f.test_idx)                    # test blocks do not overlap
        seen_test |= set(f.test_idx)
        assert ((ds["date"].iloc[f.test_idx] >= f.test_start) & (ds["date"].iloc[f.test_idx] < f.test_end)).all()
        if window == "rolling":
            assert ds["date"].iloc[f.train_idx[0]] >= cutoff - pd.DateOffset(years=1)


def test_inner_folds_are_purged_and_inside_train() -> None:
    ds = _ds(5)
    train = ds.iloc[:700].reset_index(drop=True)
    folds = inner_folds(train, val_years=2, min_rows=100)
    assert len(folds) == 2
    for fit, val in folds:
        assert fit.max() < val.min()
        assert train["target_date"].iloc[fit].max() < train["date"].iloc[val[0]]
        assert val.max() < len(train)


class _Spy:
    """Model that records what it saw at fit time and predicts 0.5."""

    seen: list[dict] = []

    def fit(self, train, features, horizon):
        _Spy.seen.append({"max_target": train["target_date"].max(), "y": train["y"].to_numpy().copy(),
                          "n": len(train)})
        return self

    def predict(self, test):
        from ml.baselines import Prediction
        n = len(test)
        return Prediction(np.full(n, 0.5), np.zeros(n), np.zeros(n), np.zeros(n))


def test_runner_trains_only_on_purged_rows_and_shuffle_keeps_test_labels() -> None:
    ds = _ds(5)
    folds = walk_forward_folds(ds, "2006-01-01", "QS", min_train_rows=200)
    _Spy.seen = []
    preds, log, _ = run_walk_forward(ds, folds, {"spy": _Spy}, list(FEATS), 5, "expanding")
    for f, s in zip(folds, _Spy.seen):
        assert s["max_target"] < ds["date"].iloc[f.test_idx[0]]
    assert (log["train_last_target"] < log["test_first"]).all()
    # predictions carry the real test labels
    real = ds.set_index("date")["y"]
    assert np.array_equal(preds.set_index("date")["y"].to_numpy(), real.loc[preds["date"]].to_numpy())

    _Spy.seen = []
    sh_preds, _, _ = run_walk_forward(ds, folds, {"spy": _Spy}, list(FEATS), 5, "expanding", shuffle_seed=1)
    first_train = ds.iloc[folds[0].train_idx]["y"].to_numpy()
    assert not np.array_equal(_Spy.seen[0]["y"], first_train)               # train labels permuted
    assert sorted(_Spy.seen[0]["y"]) == sorted(first_train)
    assert np.array_equal(sh_preds["y"].to_numpy(), preds["y"].to_numpy())  # test labels untouched
