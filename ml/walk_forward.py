"""Walk-forward runner: refit every model at each fold boundary, predict the next block, collect OOS predictions."""

from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np
import pandas as pd

from ml.splits import Fold

logger = logging.getLogger("ml.walk_forward")

ModelFactory = Callable[[], object]


def run_walk_forward(ds: pd.DataFrame, folds: list[Fold], factories: dict[str, ModelFactory],
                     features: list[str], horizon: int, window: str, shuffle_seed: int | None = None,
                     keep_models: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (predictions, fold log, kept models by name -> list per fold).

    With `shuffle_seed`, the training targets (y and ret together) are permuted inside each fold: a sanity check,
    the OOS AUC against the real test labels must fall to ~0.5.
    """
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    preds, log, kept = [], [], {k: [] for k in keep_models}
    for fold in folds:
        train = ds.iloc[fold.train_idx].reset_index(drop=True)
        test = ds.iloc[fold.test_idx].reset_index(drop=True)
        if rng is not None:
            perm = rng.permutation(len(train))
            train[["y", "ret"]] = train[["y", "ret"]].to_numpy()[perm]
        for name, make in factories.items():
            t0 = time.perf_counter()
            model = make().fit(train, features, horizon)
            out = model.predict(test)
            preds.append(pd.DataFrame({
                "date": test["date"], "target_date": test["target_date"], "horizon": horizon, "window": window,
                "fold": fold.fold_id, "model": name, "prob": out.prob, "cls": out.cls, "signal": out.signal,
                "ret_hat": out.ret_hat, "y": test["y"], "ret": test["ret"], "ret_1d": test["ret_1d"],
            }))
            log.append({"horizon": horizon, "window": window, "fold": fold.fold_id, "model": name,
                        "test_start": fold.test_start.date().isoformat(), "n_train": len(train), "n_test": len(test),
                        "train_first": train["date"].iloc[0].date().isoformat(),
                        "train_last": train["date"].iloc[-1].date().isoformat(),
                        "train_last_target": train["target_date"].max().date().isoformat(),
                        "test_first": test["date"].iloc[0].date().isoformat(),
                        "seconds": round(time.perf_counter() - t0, 3), **{k: v for k, v in out.info.items()
                                                                           if np.isscalar(v)}})
            if name in kept:
                kept[name].append((fold, model))
        logger.debug("fold %s %s h=%d done", fold.fold_id, window, horizon)
    return pd.concat(preds, ignore_index=True), pd.DataFrame(log), kept
