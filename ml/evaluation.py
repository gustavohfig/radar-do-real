"""Turn OOS predictions into metric tables: CIs, model-vs-baseline tests, per-year/regime, strategy, importance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml import metrics as M
from ml.config import BacktestConfig

BASELINES = ("base_rate", "random_walk", "momentum_1d", "momentum_5d", "logistic")
REGIMES = {"2015 (crise fiscal)": (2015, 2015), "2020 (covid)": (2020, 2020), "2022-2026": (2022, 2026)}


MODEL_ORDER = ("base_rate", "random_walk", "momentum_1d", "momentum_5d", "logistic", "ridge", "lightgbm", "lightgbm_reg")


def _wide(preds: pd.DataFrame, col: str) -> pd.DataFrame:
    w = preds.pivot(index="date", columns="model", values=col).sort_index()
    order = [m for m in MODEL_ORDER if m in w.columns] + [m for m in w.columns if m not in MODEL_ORDER]
    return w[order]


def common_frame(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep only dates predicted by every model (all models are compared on exactly the same rows)."""
    n_models = preds["model"].nunique()
    ok = preds.groupby("date")["model"].transform("nunique") == n_models
    return preds.loc[ok].sort_values(["model", "date"]).reset_index(drop=True)


def classification_table(preds: pd.DataFrame, cfg: BacktestConfig, horizon: int) -> dict:
    """Point metrics + block-bootstrap 95% CI per model, strategy P&L at several costs, buy-and-hold."""
    preds = common_frame(preds)
    prob, cls, sig = _wide(preds, "prob"), _wide(preds, "cls"), _wide(preds, "signal")
    first = preds.drop_duplicates("date").set_index("date").sort_index()
    y, ret_1d = first["y"].to_numpy(), first["ret_1d"].to_numpy()
    n = len(y)
    idx = M.block_bootstrap_indices(n, cfg.n_boot, cfg.block_len, cfg.seed)
    yb = y[idx]
    out = {"n_test": n, "test_first": str(first.index[0].date()), "test_last": str(first.index[-1].date()),
           "share_up_test": float(y.mean()), "models": {}}
    bh = M.strategy_returns(np.ones(n), ret_1d, 1, 0.0)
    out["buy_and_hold_usd"] = {**M.strategy_summary(bh), "sharpe_ci95": M.ci(M.sharpe_rows(bh[idx]))}
    for name in prob.columns:
        p, c, s = prob[name].to_numpy(), cls[name].to_numpy(), sig[name].to_numpy()
        point = M.classification_point(y, p, c)
        pb, cb = p[idx], c[idx]
        boots = {
            "accuracy": (cb == yb).mean(axis=1),
            "balanced_accuracy": M.balanced_accuracy(yb, cb),
            "roc_auc": M.auc(yb, pb),
            "brier": M.brier_obs(yb, pb).mean(axis=1),
            "log_loss": M.logloss_obs(yb, pb).mean(axis=1),
        }
        strat = {}
        for cost in cfg.cost_grid_bps:
            net = M.strategy_returns(s, ret_1d, horizon, cost)
            summ = M.strategy_summary(net)
            if cost == cfg.cost_bps:
                summ["ann_return_ci95"] = M.ci(net[idx].mean(axis=1) * M.TRADING_DAYS)
                summ["sharpe_ci95"] = M.ci(M.sharpe_rows(net[idx]))
                expo = M.strategy_returns(s, np.ones(n), horizon, 0.0)
                summ["turnover_per_year"] = float(np.abs(np.diff(expo, prepend=0)).sum() / n * M.TRADING_DAYS)
                summ["share_long"] = float(np.mean(s > 0))
            strat[f"{cost:g}bps"] = summ
        out["models"][name] = {**point, "ci95": {k: M.ci(v) for k, v in boots.items()}, "strategy": strat}
    return out


def compare_to_baselines(preds: pd.DataFrame, cfg: BacktestConfig, horizon: int, model: str = "lightgbm") -> dict:
    """Is `model` better than the best baseline? DM test (HAC, HLN) and paired block bootstrap on loss diffs.

    The best baseline is picked ex post on the test set by each loss (conservative: favours the baseline).
    """
    preds = common_frame(preds)
    prob = _wide(preds, "prob")
    y = preds.drop_duplicates("date").set_index("date").sort_index()["y"].to_numpy()
    idx = M.block_bootstrap_indices(len(y), cfg.n_boot, cfg.block_len, cfg.seed + 1)
    res = {}
    for loss_name, fn in (("log_loss", M.logloss_obs), ("brier", M.brier_obs)):
        losses = {m: fn(y, prob[m].to_numpy()) for m in prob.columns}
        cands = [b for b in BASELINES if b in losses]
        best = min(cands, key=lambda b: losses[b].mean())
        res[loss_name] = {}
        for ref in dict.fromkeys([best, "base_rate", "logistic"]):
            d = losses[ref] - losses[model]           # > 0  => model better
            boot = d[idx].mean(axis=1)
            res[loss_name][ref] = {
                "is_best_baseline": ref == best, "baseline_loss": float(losses[ref].mean()),
                "model_loss": float(losses[model].mean()),
                "diff_ci95": M.ci(boot), "bootstrap_p_one_sided": float(np.mean(boot <= 0)),
                **M.diebold_mariano(losses[ref], losses[model], horizon)}
    return res


def by_period(preds: pd.DataFrame, models: tuple[str, ...] = ("base_rate", "momentum_1d", "logistic", "lightgbm")) -> dict:
    """AUC, log loss and accuracy per year and per regime (no CI: small samples, read with care)."""
    preds = common_frame(preds)
    preds = preds.assign(year=preds["date"].dt.year)
    out = {"by_year": {}, "by_regime": {}}

    def stats(g: pd.DataFrame) -> dict:
        y, p, c = g["y"].to_numpy(), g["prob"].to_numpy(), g["cls"].to_numpy()
        return {"n": len(g), "share_up": float(y.mean()), "roc_auc": float(M.auc(y, p)),
                "log_loss": float(M.logloss_obs(y, p).mean()), "accuracy": float((c == y).mean())}

    for m in models:
        g = preds.loc[preds["model"] == m]
        if g.empty:
            continue
        out["by_year"][m] = {int(yr): stats(gy) for yr, gy in g.groupby("year")}
        out["by_regime"][m] = {k: stats(g.loc[g["year"].between(a, b)]) for k, (a, b) in REGIMES.items()
                               if g["year"].between(a, b).any()}
    return out


def regression_table(preds: pd.DataFrame, cfg: BacktestConfig) -> dict:
    """RMSE/MAE/R2_oos (vs zero forecast) with block-bootstrap CI on R2_oos and on the MSE gain."""
    preds = common_frame(preds)
    rh = _wide(preds, "ret_hat")
    ret = preds.drop_duplicates("date").set_index("date").sort_index()["ret"].to_numpy()
    idx = M.block_bootstrap_indices(len(ret), cfg.n_boot, cfg.block_len, cfg.seed + 2)
    out = {"n_test": len(ret), "models": {}}
    rb = ret[idx]
    sse0 = (rb ** 2).sum(axis=1)
    for name in rh.columns:
        pr = rh[name].to_numpy()
        point = M.regression_point(ret, pr)
        r2b = 1 - ((rb - pr[idx]) ** 2).sum(axis=1) / sse0
        out["models"][name] = {**point, "r2_oos_ci95": M.ci(r2b)}
    return out


def permutation_importance(ds: pd.DataFrame, kept: list, features: list[str], cfg: BacktestConfig,
                           top: int | None = None) -> pd.DataFrame:
    """Permutation importance on the OOS test blocks: each feature is shuffled inside each fold's test block and
    predicted with that fold's model. Reports the increase in log loss and the drop in AUC (mean of repeats)."""
    rng = np.random.default_rng(cfg.seed + 3)
    tests = [(ds.iloc[f.test_idx].reset_index(drop=True), m) for f, m in kept]
    y = np.concatenate([t["y"].to_numpy() for t, _ in tests])
    base_p = np.concatenate([m.predict_raw(t) for t, m in tests])
    base_ll, base_auc = M.logloss_obs(y, base_p).mean(), M.auc(y, base_p)
    gains = pd.concat([m.gain_importance() / max(m.gain_importance().sum(), 1e-12) for _, m in kept], axis=1).mean(axis=1)
    rows = []
    for f in features:
        dll, dauc = [], []
        for _ in range(cfg.perm_repeats):
            ps = []
            for t, m in tests:
                tp = t.copy()
                tp[f] = rng.permutation(tp[f].to_numpy())
                ps.append(m.predict_raw(tp))
            p = np.concatenate(ps)
            dll.append(M.logloss_obs(y, p).mean() - base_ll)
            dauc.append(base_auc - M.auc(y, p))
        rows.append({"feature": f, "gain_share": float(gains.get(f, 0.0)),
                     "perm_logloss_increase": float(np.mean(dll)), "perm_auc_drop": float(np.mean(dauc))})
    df = pd.DataFrame(rows).sort_values("gain_share", ascending=False).reset_index(drop=True)
    return df.head(top) if top else df
