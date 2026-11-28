"""Out-of-sample metrics, a cost-aware long/short strategy, block bootstrap CIs and loss-difference tests."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, rankdata

EPS = 1e-6
TRADING_DAYS = 252


# ---------- point metrics (vectorised over rows of a 2-D array: one row per bootstrap sample) ----------

def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1 - EPS)


def logloss_obs(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-observation log loss."""
    p = _clip(p)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier_obs(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-observation Brier score."""
    return (p - y) ** 2


def auc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """ROC AUC (Mann-Whitney with average ranks for ties); works on 1-D or row-wise on 2-D arrays."""
    y2, p2 = np.atleast_2d(y), np.atleast_2d(p)
    ranks = rankdata(p2, axis=1)
    n_pos = y2.sum(axis=1)
    n_neg = y2.shape[1] - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((ranks * y2).sum(axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return out if np.ndim(y) > 1 else out[0]


def balanced_accuracy(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Mean of the recall of each class; row-wise on 2-D arrays."""
    y2, h2 = np.atleast_2d(y), np.atleast_2d(yhat)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = ((h2 == 1) & (y2 == 1)).sum(axis=1) / (y2 == 1).sum(axis=1)
        tnr = ((h2 == 0) & (y2 == 0)).sum(axis=1) / (y2 == 0).sum(axis=1)
    out = (tpr + tnr) / 2
    return out if np.ndim(y) > 1 else out[0]


def classification_point(y: np.ndarray, p: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """Accuracy, balanced accuracy, AUC, Brier and log loss on one sample."""
    return {
        "accuracy": float(np.mean(yhat == y)),
        "balanced_accuracy": float(balanced_accuracy(y, yhat)),
        "roc_auc": float(auc(y, p)),
        "brier": float(np.mean(brier_obs(y, p))),
        "log_loss": float(np.mean(logloss_obs(y, p))),
    }


# ---------- strategy ----------

def strategy_returns(signal: np.ndarray, ret_1d: np.ndarray, horizon: int, cost_bps: float) -> np.ndarray:
    """Daily net log returns of a long/short USD position, no leverage.

    `signal[t]` in {-1, 0, +1} is decided with information of D=t. For horizon h each signal opens a 1/h tranche
    held for h days (overlapping tranches), so the exposure on day t is the mean of the last h signals, always in
    [-1, 1]. `ret_1d[t]` = log(PTAX[t+1]/PTAX[t]). Cost = cost_bps * |change in exposure|. FX carry is ignored.
    """
    s = np.asarray(signal, dtype=float)
    expo = np.convolve(s, np.ones(horizon) / horizon)[: len(s)] if horizon > 1 else s
    if horizon > 1:  # first h-1 days: only the tranches already opened
        expo[: horizon - 1] = np.cumsum(s[: horizon - 1]) / horizon
    turnover = np.abs(np.diff(expo, prepend=0.0))
    return expo * ret_1d - cost_bps * 1e-4 * turnover


def strategy_summary(net: np.ndarray, expo_turnover: float | None = None) -> dict[str, float]:
    """Annualised return, volatility, Sharpe (no risk-free) and cumulative log return."""
    mu, sd = float(np.mean(net)), float(np.std(net, ddof=1))
    out = {"ann_return": mu * TRADING_DAYS, "ann_vol": sd * math.sqrt(TRADING_DAYS),
           "sharpe": mu / sd * math.sqrt(TRADING_DAYS) if sd > 0 else 0.0, "cum_log_return": float(np.sum(net))}
    if expo_turnover is not None:
        out["turnover_per_year"] = expo_turnover
    return out


def sharpe_rows(net2d: np.ndarray) -> np.ndarray:
    """Row-wise annualised Sharpe."""
    sd = net2d.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, net2d.mean(axis=1) / sd * math.sqrt(TRADING_DAYS), 0.0)


# ---------- regression ----------

def regression_point(ret: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, out-of-sample R2 against the zero forecast and sign hit rate (on non-zero predictions)."""
    err = ret - pred
    sse0 = float(np.sum(ret ** 2))
    nz = pred != 0
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "r2_oos_vs_zero": 1 - float(np.sum(err ** 2)) / sse0,
            "sign_hit_rate": float(np.mean(np.sign(pred[nz]) == np.sign(ret[nz]))) if nz.any() else float("nan")}


# ---------- bootstrap and tests ----------

def block_bootstrap_indices(n: int, n_boot: int, block_len: int, seed: int) -> np.ndarray:
    """Circular moving-block bootstrap indices, shape (n_boot, n). Same indices for every model (paired)."""
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_len)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile confidence interval, ignoring NaN."""
    lo, hi = np.nanquantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int) -> dict[str, float]:
    """DM test of d = loss_a - loss_b (positive mean => b is better), Newey-West HAC variance and HLN correction.

    One-sided p-value for H1: E[d] > 0.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    lag = max(horizon - 1, int(math.floor(4 * (n / 100) ** (2 / 9))))
    dc = d - d.mean()
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for k in range(1, lag + 1):
        gk = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2 * (1 - k / (lag + 1)) * gk
    stat = d.mean() / math.sqrt(var / n) if var > 0 else 0.0
    hln = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat_hln = stat * hln
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat_hln), "nw_lag": lag,
            "p_value_one_sided": float(1 - norm.cdf(stat_hln))}
