"""Synthetic gold.features_daily frames for the ML tests (no DuckDB, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_gold(n: int = 900, start: str = "2005-01-03", seed: int = 7, signal: float = 0.0,
                   future_days: int = 5) -> pd.DataFrame:
    """Business-day frame with the gold contract: features, provenance/flag columns and forward targets.

    `signal` > 0 makes `feat_a` predictive of the next-day return (for sanity checks). The last rows have a
    calendar `target_date_*` but NULL targets, exactly like the real gold.
    """
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, periods=n + future_days)
    dates = cal[:n]
    feat_a = rng.normal(size=n)
    eps = rng.normal(scale=0.01, size=n)
    ret_next = signal * 0.01 * feat_a + eps                     # log(P[t+1]/P[t])
    logp = np.concatenate([[np.log(5.0)], np.log(5.0) + np.cumsum(ret_next)])  # n+1 prices
    ptax = np.exp(logp[:n])
    fx_ret_1d = np.concatenate([[np.nan], np.diff(logp[:n])])
    fx_ret_5d = pd.Series(logp[:n]).diff(5).to_numpy()
    tdate1 = cal[1:n + 1]
    tdate5 = cal[5:n + 5]
    tret1 = ret_next.copy()
    # only PTAX of dates[0..n-1] is observed: the target exists when target_date <= dates[-1]
    tret5 = np.array([logp[i + 5] - logp[i] if i + 5 <= n - 1 else np.nan for i in range(n)])
    tret1[-1] = np.nan  # PTAX of the next day not published yet
    gold = pd.DataFrame({
        "date": dates,
        "ptax_sell": ptax, "ptax_buy": ptax * 0.9998, "fx_spread": ptax * 0.0002,
        "fx_ret_1d": fx_ret_1d, "fx_ret_5d": fx_ret_5d,
        "feat_a": feat_a, "feat_b": rng.normal(size=n),
        "selic_target": np.round(10 + np.cumsum(rng.normal(scale=0.01, size=n)), 2),
        "day_of_week": dates.day_of_week.to_numpy() + 1,
        "vix_age_days": rng.integers(0, 3, size=n),
        "ipca_available_date": dates - pd.Timedelta(days=10),
        "focus_selic_eoy_is_fallback": rng.random(n) > 0.5,
        "is_complete": True,
        "target_date_1d": tdate1, "target_date_5d": tdate5,
        "target_ret_1d": tret1, "target_ret_5d": tret5,
    })
    gold["target_up_1d"] = pd.array(np.where(np.isnan(tret1), None, tret1 > 0), dtype="boolean")
    gold["target_up_5d"] = pd.array(np.where(np.isnan(tret5), None, tret5 > 0), dtype="boolean")
    return gold
