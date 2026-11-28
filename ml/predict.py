"""predict_latest(): train on the whole known history and forecast the last gold date (used by Phase 8)."""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path

import pandas as pd

from ml.baselines import ConstantRate
from ml.config import HORIZONS, ML_DATA_DIR, BacktestConfig
from ml.data import build_dataset, load_extract, resolve_features
from ml.model import LGBMModel, LogisticModel
from ml.splits import purged_train_mask

logger = logging.getLogger("ml.predict")


def _value(x) -> float | None:
    """JSON-safe feature value: NaN -> None."""
    v = float(x)
    return None if math.isnan(v) else v


def train_data_sha(train: pd.DataFrame, feats: list[str]) -> str:
    """sha256 of the training rows actually used (date, target_date, y and features, in model order)."""
    cols = train[["date", "target_date", "y", *feats]]
    return hashlib.sha256(pd.util.hash_pandas_object(cols, index=False).to_numpy().tobytes()).hexdigest()


def predict_latest(horizons: tuple[int, ...] = HORIZONS, cfg: BacktestConfig = BacktestConfig(),
                   refresh: bool = False, out_dir: Path = ML_DATA_DIR, gold: pd.DataFrame | None = None,
                   return_booster: bool = False) -> dict:
    """Forecast P(USD/BRL up) for the last date of gold.features_daily, for each horizon.

    Training rows: is_complete and target already observed at the PTAX of the forecast date
    (target_date <= forecast date). Same tuning procedure as the backtest. Returns plain (JSON-safe) dicts;
    with `return_booster=True` each horizon also carries the fitted `lightgbm.Booster` under "booster".
    """
    if gold is None:
        gold, _ = load_extract(out_dir, refresh=refresh)
    feats = list(resolve_features(cfg, gold))
    last = gold.iloc[-1]
    if not bool(last["is_complete"]):
        raise ValueError(f"last gold row {last['date'].date()} is not complete; cannot forecast")
    forecast_date = pd.Timestamp(last["date"])
    out = {"forecast_date": forecast_date.date().isoformat(), "horizons": {}}
    for h in horizons:
        ds = build_dataset(gold, h, tuple(feats), cfg.data_start)
        train = ds.loc[purged_train_mask(ds["date"], ds["target_date"], forecast_date + pd.Timedelta(days=1))]
        train = train.reset_index(drop=True)
        x_new = build_dataset(gold, h, tuple(feats), cfg.data_start, require_target=False).iloc[[-1]]
        if x_new["date"].iloc[0] != forecast_date:
            raise RuntimeError(f"h={h}: last usable row {x_new['date'].iloc[0].date()} != forecast date")
        lgbm = LGBMModel("binary", cfg.inner_val_years).fit(train, feats, h)
        logit = LogisticModel(cfg.inner_val_years).fit(train, feats, h)
        base = ConstantRate().fit(train, feats, h)
        p = float(lgbm.predict(x_new).prob[0])
        contrib = lgbm.booster.predict(x_new[feats], pred_contrib=True)[0]   # SHAP, log-odds; last = bias
        if abs(contrib.sum() - math.log(p / (1 - p))) > 1e-6:
            raise RuntimeError(f"h={h}: SHAP contributions do not add up to the logit")
        contribs = sorted(({"feature": f, "value": _value(x_new[f].iloc[0]), "contrib": float(c)}
                           for f, c in zip(feats, contrib[:-1])), key=lambda d: abs(d["contrib"]), reverse=True)
        gains = lgbm.gain_importance()
        top = (gains / gains.sum()).sort_values(ascending=False).head(10)
        out["horizons"][str(h)] = {
            "target_date": pd.Timestamp(last[f"target_date_{h}d"]).date().isoformat(),
            "prob_up_lightgbm": p, "signal": "alta do USD" if p > 0.5 else "queda do USD",
            "prob_up_logistic": float(logit.predict(x_new).prob[0]), "base_rate_train": base.p,
            "n_train": len(train), "train_last_date": train["date"].iloc[-1].date().isoformat(),
            "lgbm_params": {**lgbm.cfg, "n_rounds": lgbm.n_rounds}, "logistic_C": logit.C,
            "top_features": [{"feature": f, "gain_share": float(g), "value": _value(x_new[f].iloc[0])}
                             for f, g in top.items()],
            # added for Phase 8 (backward compatible):
            "features": list(feats),
            "contributions": contribs, "contrib_bias": float(contrib[-1]),
            "train_data_sha": train_data_sha(train, feats),
        }
        if return_booster:
            out["horizons"][str(h)]["booster"] = lgbm.booster
        logger.info("h=%d %s -> %s: P(up)=%.3f (n_train=%d)", h, out["forecast_date"],
                    out["horizons"][str(h)]["target_date"], p, len(train))
    return out


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(predict_latest(), indent=2, ensure_ascii=False))
