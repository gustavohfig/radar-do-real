"""Naive baselines. Every statistic they use is estimated on the training window only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Prediction:
    """Model output for a test block: P(up), hard class, trading signal in {-1,0,1} and a return forecast."""

    prob: np.ndarray
    cls: np.ndarray
    signal: np.ndarray
    ret_hat: np.ndarray
    info: dict = field(default_factory=dict)


def _sign(x: np.ndarray) -> np.ndarray:
    return np.sign(np.nan_to_num(x, nan=0.0))


class ConstantRate:
    """(a) P(up) = base rate of the training window; signal = side of the majority class."""

    name = "base_rate"

    def fit(self, train: pd.DataFrame, features: list[str], horizon: int) -> "ConstantRate":
        self.p = float(train["y"].mean())
        self.mu = float(train["ret"].mean())
        return self

    def predict(self, test: pd.DataFrame) -> Prediction:
        n = len(test)
        side = 1.0 if self.p > 0.5 else -1.0
        return Prediction(np.full(n, self.p), np.full(n, float(self.p > 0.5)), np.full(n, side),
                          np.full(n, self.mu), {"base_rate": self.p})


class RandomWalk:
    """(b) Random walk: return forecast 0, P(up) = 0.5, class = training majority, no position (flat)."""

    name = "random_walk"

    def fit(self, train: pd.DataFrame, features: list[str], horizon: int) -> "RandomWalk":
        self.majority = float(train["y"].mean() > 0.5)
        return self

    def predict(self, test: pd.DataFrame) -> Prediction:
        n = len(test)
        return Prediction(np.full(n, 0.5), np.full(n, self.majority), np.zeros(n), np.zeros(n))


class Momentum:
    """(c) Naive momentum: signal = sign of a past return column (fx_ret_1d or fx_ret_5d).

    The hard class follows the sign. P(up | sign) and E[ret | sign] are frequencies of the training window
    (Laplace smoothing), so that probabilistic metrics are defined.
    """

    def __init__(self, column: str):
        self.column = column
        self.name = f"momentum_{column.removeprefix('fx_ret_')}"

    def fit(self, train: pd.DataFrame, features: list[str], horizon: int) -> "Momentum":
        s = _sign(train[self.column].to_numpy())
        y, r = train["y"].to_numpy(), train["ret"].to_numpy()
        self.p_by_sign = {k: (y[s == k].sum() + 1) / ((s == k).sum() + 2) for k in (-1.0, 0.0, 1.0)}
        self.mu_by_sign = {k: float(r[s == k].mean()) if (s == k).any() else 0.0 for k in (-1.0, 0.0, 1.0)}
        self.majority = float(y.mean() > 0.5)
        return self

    def predict(self, test: pd.DataFrame) -> Prediction:
        s = _sign(test[self.column].to_numpy())
        prob = np.array([self.p_by_sign[k] for k in s])
        cls = np.where(s > 0, 1.0, np.where(s < 0, 0.0, self.majority))
        return Prediction(prob, cls, s, np.array([self.mu_by_sign[k] for k in s]))
