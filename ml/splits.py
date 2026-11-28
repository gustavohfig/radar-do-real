"""Temporal splits with purge: a training row is usable only if its target was already known before the test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Index arrays (positions in the dataset) of one walk-forward step."""

    fold_id: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp       # exclusive
    train_idx: np.ndarray
    test_idx: np.ndarray


def purged_train_mask(dates: pd.Series, target_dates: pd.Series, cutoff: pd.Timestamp,
                      window_start: pd.Timestamp | None = None) -> np.ndarray:
    """Rows whose target date is strictly before `cutoff` (purge of the horizon) and, optionally, in the window.

    For horizon h this drops the last h rows before the cutoff: their targets overlap the test period.
    """
    mask = (target_dates < cutoff).to_numpy() & (dates < cutoff).to_numpy()
    if window_start is not None:
        mask &= (dates >= window_start).to_numpy()
    return mask


def walk_forward_folds(ds: pd.DataFrame, test_start: str, refit_freq: str, window: str = "expanding",
                       rolling_years: int = 5, min_train_rows: int = 1000) -> list[Fold]:
    """Folds with re-training at each `refit_freq` boundary from `test_start` to the last row."""
    dates, tdates = ds["date"], ds["target_date"]
    starts = pd.date_range(pd.Timestamp(test_start), dates.iloc[-1] + pd.Timedelta(days=1), freq=refit_freq)
    starts = list(starts) + [dates.iloc[-1] + pd.Timedelta(days=1)]
    folds = []
    for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        test_idx = np.flatnonzero(((dates >= a) & (dates < b)).to_numpy())
        if len(test_idx) == 0:
            continue
        cutoff = dates.iloc[test_idx[0]]
        wstart = cutoff - pd.DateOffset(years=rolling_years) if window == "rolling" else None
        train_idx = np.flatnonzero(purged_train_mask(dates, tdates, cutoff, wstart))
        if len(train_idx) < min_train_rows:
            continue
        if not tdates.iloc[train_idx].max() < cutoff:
            raise RuntimeError("purge violated")
        if not train_idx.max() < test_idx.min():
            raise RuntimeError("temporal order violated")
        folds.append(Fold(k, a, b, train_idx, test_idx))
    return folds


def inner_folds(train: pd.DataFrame, val_years: int, min_rows: int = 500) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged 1-year validation blocks at the end of the training set (tuning never sees the outer test)."""
    dates, tdates = train["date"], train["target_date"]
    end = dates.iloc[-1] + pd.Timedelta(days=1)
    out = []
    for k in range(val_years, 0, -1):
        vs, ve = end - pd.DateOffset(years=k), end - pd.DateOffset(years=k - 1)
        val = np.flatnonzero(((dates >= vs) & (dates < ve)).to_numpy())
        if len(val) == 0:
            continue
        fit = np.flatnonzero(purged_train_mask(dates, tdates, dates.iloc[val[0]]))
        if len(fit) >= min_rows:
            out.append((fit, val))
    return out
