"""CLI: walk-forward backtest of baselines vs LightGBM for the USD/BRL direction.

    .venv/Scripts/python.exe -m ml.backtest --horizon 1 5 [--refresh] [--refit-freq QS] [--n-boot 1000]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ml import evaluation as E
from ml.baselines import ConstantRate, Momentum, RandomWalk
from ml.config import ML_DATA_DIR, RESULTS_DIR, BacktestConfig
from ml.data import build_dataset, check_features, class_balance, load_extract, resolve_features
from ml.model import LGBMModel, LogisticModel, RidgeModel
from ml.report import write_report
from ml.splits import walk_forward_folds
from ml.walk_forward import run_walk_forward

logger = logging.getLogger("ml.backtest")
WINDOWS = ("expanding", "rolling")
SHUFFLE_LGBM_PARAMS = {"num_leaves": 4, "min_data_in_leaf": 100, "n_rounds": 300}


def classification_factories(cfg: BacktestConfig) -> dict:
    """Every model is refitted from scratch on each fold's training window."""
    return {
        "base_rate": ConstantRate, "random_walk": RandomWalk,
        "momentum_1d": lambda: Momentum("fx_ret_1d"), "momentum_5d": lambda: Momentum("fx_ret_5d"),
        "logistic": lambda: LogisticModel(cfg.inner_val_years),
        "lightgbm": lambda: LGBMModel("binary", cfg.inner_val_years),
    }


def fold_summary(ds: pd.DataFrame, folds: list, horizon: int) -> dict:
    """Sizes of train/test and the purge actually applied (rows between the last train row and the test)."""
    gaps = [int(f.test_idx[0] - f.train_idx[-1] - 1) for f in folds]
    leak = [f.fold_id for f in folds if ds["target_date"].iloc[f.train_idx].max() >= ds["date"].iloc[f.test_idx[0]]]
    return {"n_folds": len(folds), "n_train_min": int(min(len(f.train_idx) for f in folds)),
            "n_train_max": int(max(len(f.train_idx) for f in folds)),
            "n_test_total": int(sum(len(f.test_idx) for f in folds)),
            "purge_rows_min": min(gaps), "purge_rows_max": max(gaps), "folds_with_target_overlap": leak,
            "expected_purge_rows": horizon}


def run_horizon(gold: pd.DataFrame, horizon: int, cfg: BacktestConfig) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run every model/window for one horizon and evaluate. Returns (metrics, predictions, fold log)."""
    feats = list(cfg.features)
    check_features(feats, gold.columns)
    ds = build_dataset(gold, horizon, cfg.features, cfg.data_start)
    res: dict = {"horizon": horizon, "n_dataset": len(ds), "class_balance": class_balance(ds), "windows": {}}
    all_preds, all_logs = [], []
    t0 = time.perf_counter()
    kept_lgbm = None
    exp_folds = None
    for window in WINDOWS:
        folds = walk_forward_folds(ds, cfg.test_start, cfg.refit_freq, window, cfg.rolling_years, cfg.min_train_rows)
        tw = time.perf_counter()
        preds, log, kept = run_walk_forward(ds, folds, classification_factories(cfg), feats, horizon, window,
                                            keep_models=("lightgbm",) if window == "expanding" else ())
        all_preds.append(preds.assign(run="classification"))
        all_logs.append(log)
        res["windows"][window] = {
            "folds": fold_summary(ds, folds, horizon), "seconds": round(time.perf_counter() - tw, 1),
            "train_balance_first_fold": float(ds["y"].iloc[folds[0].train_idx].mean()),
            "metrics": E.classification_table(preds, cfg, horizon),
            "vs_baselines": E.compare_to_baselines(preds, cfg, horizon),
        }
        if window == "expanding":
            kept_lgbm, exp_folds = kept["lightgbm"], folds
            res["by_period"] = E.by_period(preds)
            lgb_log = log.loc[log["model"] == "lightgbm"]
            res["lgbm_chosen_params"] = lgb_log.groupby(["num_leaves", "min_data_in_leaf"]).size().rename(
                "folds").reset_index().to_dict("records")
            res["lgbm_rounds"] = {"min": int(lgb_log["n_rounds"].min()), "median": float(lgb_log["n_rounds"].median()),
                                  "max": int(lgb_log["n_rounds"].max())}
            res["logistic_C"] = log.loc[log["model"] == "logistic", "C"].value_counts().to_dict()
        logger.info("h=%d %s: %d folds in %.1fs", horizon, window, len(folds), time.perf_counter() - tw)

    # secondary task: regression of the return (expanding only)
    reg_preds, reg_log, _ = run_walk_forward(ds, exp_folds, {"ridge": lambda: RidgeModel(cfg.inner_val_years),
                                                             "lightgbm_reg": lambda: LGBMModel("l2", cfg.inner_val_years)},
                                             feats, horizon, "expanding")
    base_exp = all_preds[0].loc[all_preds[0]["model"].isin(["base_rate", "random_walk", "momentum_1d", "momentum_5d"])]
    res["regression"] = E.regression_table(pd.concat([base_exp, reg_preds]), cfg)
    all_preds.append(reg_preds.assign(run="regression"))
    all_logs.append(reg_log)

    # sanity: shuffled training targets -> AUC ~ 0.5 on the real test labels
    sh_preds, sh_log, _ = run_walk_forward(
        ds, exp_folds, {"logistic": lambda: LogisticModel(cfg.inner_val_years),
                        "lightgbm": lambda: LGBMModel("binary", tune=False, params=SHUFFLE_LGBM_PARAMS)},
        feats, horizon, "expanding", shuffle_seed=cfg.seed)
    sh = E.classification_table(sh_preds, replace(cfg, cost_grid_bps=(cfg.cost_bps,)), horizon)
    res["sanity_shuffled_target"] = {m: {"roc_auc": v["roc_auc"], "roc_auc_ci95": v["ci95"]["roc_auc"],
                                         "log_loss": v["log_loss"]} for m, v in sh["models"].items()}
    all_preds.append(sh_preds.assign(run="shuffled_target"))

    imp = E.permutation_importance(ds, kept_lgbm, feats, cfg)
    res["importance"] = imp.to_dict("records")
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res, pd.concat(all_preds, ignore_index=True), pd.concat(all_logs, ignore_index=True)


def run_backtest(horizons: list[int], cfg: BacktestConfig, refresh: bool = False,
                 out_dir: Path = ML_DATA_DIR, results_dir: Path = RESULTS_DIR, tag: str = "",
                 with_news: bool = False, notes: list[str] | None = None) -> dict:
    """Full backtest: writes OOS predictions, metrics JSON and the markdown report.

    Features are discovered from the gold columns (ml.data.discover_features) unless cfg.features pins them.
    `with_news` is the treatment arm of the news ablation (same folds, + NEWS_FEATURES).
    """
    t0 = time.perf_counter()
    gold, meta = load_extract(out_dir, refresh=refresh)
    if with_news:
        from ml.news import attach_news_features, load_labelled_news, news_daily_features
        gold = attach_news_features(gold, news_daily_features(load_labelled_news(), gold["date"]))
    cfg = replace(cfg, features=resolve_features(cfg, gold, include_news=with_news))
    logger.info("%d features: %s", len(cfg.features), ", ".join(cfg.features))
    out = {"run_date": date.today().isoformat() + (f"_{tag}" if tag else ""), "extract": meta,
           "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
           "versions": _versions(), "notes": list(notes or []), "horizons": {}}
    for h in horizons:
        res, preds, log = run_horizon(gold, h, cfg)
        sfx = f"_{tag}" if tag else ""
        preds.to_parquet(out_dir / f"oos_predictions_h{h}{sfx}.parquet", index=False)
        log.to_csv(out_dir / f"fold_log_h{h}{sfx}.csv", index=False)
        out["horizons"][str(h)] = res
    out["seconds_total"] = round(time.perf_counter() - t0, 1)
    path = out_dir / f"metrics_{out['run_date']}.json"
    path.write_text(json.dumps(out, indent=2, default=_json_default), encoding="utf-8")
    if not tag:
        (out_dir / "metrics_latest.json").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    report = write_report(out, results_dir)
    logger.info("Wrote %s and %s", path, report)
    return out


def _versions() -> dict:
    import lightgbm
    import sklearn
    return {"lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, date)):
        return o.isoformat()
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Walk-forward backtest: baselines vs LightGBM (USD/BRL direction)")
    ap.add_argument("--horizon", type=int, nargs="+", default=[1, 5], choices=[1, 5])
    ap.add_argument("--refresh", action="store_true", help="re-extract gold.features_daily from data/radar.duckdb")
    ap.add_argument("--refit-freq", default=None, help="pandas offset alias, e.g. QS (default) or MS")
    ap.add_argument("--test-start", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--cost-bps", type=float, default=None)
    ap.add_argument("--tag", default="", help="suffix for output files (sensitivity runs)")
    ap.add_argument("--exclude-features", nargs="*", default=[], metavar="PATTERN",
                    help="extra fnmatch patterns to drop from the discovered features, e.g. 'brent_*'")
    ap.add_argument("--note", action="append", default=[], help="caveat printed in the report (repeatable)")
    ap.add_argument("--with-news", action="store_true", help="add the lagged news features (ablation arm)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("lightgbm").setLevel(logging.WARNING)
    cfg = BacktestConfig()
    overrides = {k: v for k, v in {"refit_freq": args.refit_freq, "test_start": args.test_start,
                                   "n_boot": args.n_boot, "cost_bps": args.cost_bps}.items() if v is not None}
    if "cost_bps" in overrides:
        overrides["cost_grid_bps"] = tuple(sorted({0.0, overrides["cost_bps"], 5.0}))
    if args.exclude_features:
        overrides["exclude_extra"] = tuple(args.exclude_features)
    cfg = replace(cfg, **overrides)
    out = run_backtest(args.horizon, cfg, refresh=args.refresh, tag=args.tag, with_news=args.with_news, notes=args.note)
    for h, r in out["horizons"].items():
        m = r["windows"]["expanding"]["metrics"]["models"]
        print(f"h={h}: " + " | ".join(f"{k} AUC={v['roc_auc']:.3f} LL={v['log_loss']:.4f}" for k, v in m.items()))
    print(f"total {out['seconds_total']}s")


if __name__ == "__main__":
    main()
