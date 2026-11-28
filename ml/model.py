"""Learned models: standardised logistic regression / ridge (baseline d) and LightGBM, tuned inside the train only."""

from __future__ import annotations

import itertools
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.baselines import Prediction
from ml.config import SEED
from ml.metrics import logloss_obs
from ml.splits import inner_folds

logger = logging.getLogger("ml.model")

# 1e-4/1e-5 added after the first run chose the floor (1e-3) in 57 of 60 folds
LR_C_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
RIDGE_ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0)

# Strong regularisation: shallow trees, big leaves, L2, subsampling. Only two knobs are tuned.
LGBM_FIXED = {
    "learning_rate": 0.03, "max_depth": 3, "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1,
    "lambda_l2": 10.0, "min_gain_to_split": 0.0, "max_bin": 63, "verbose": -1, "deterministic": True,
    "force_col_wise": True, "num_threads": 4, "seed": SEED, "bagging_seed": SEED, "feature_fraction_seed": SEED,
}
LGBM_GRID = {"num_leaves": (4, 8), "min_data_in_leaf": (100, 400)}
LGBM_MAX_ROUNDS = 1000
LGBM_EARLY_STOP = 50
LGBM_MIN_ROUNDS = 10


def _linear_pipeline(estimator) -> Pipeline:
    """Imputer + scaler + estimator; the whole pipeline is fitted on the training rows only."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("est", estimator)])


def _tune_linear(train: pd.DataFrame, features: list[str], grid: tuple[float, ...], make, score, val_years: int):
    """Pick the grid value with the best mean inner-validation score (lower is better)."""
    folds = inner_folds(train, val_years)
    if not folds:
        return grid[len(grid) // 2], {}
    X, scores = train[features], {}
    for g in grid:
        s = []
        for fit, val in folds:
            m = _linear_pipeline(make(g)).fit(X.iloc[fit], train[score.target].iloc[fit])
            s.append(score(m, X.iloc[val], train[score.target].iloc[val].to_numpy()))
        scores[g] = float(np.mean(s))
    return min(scores, key=scores.get), scores


class _LogLossScore:
    target = "y"

    def __call__(self, m, X, y):
        return float(np.mean(logloss_obs(y, m.predict_proba(X)[:, 1])))


class _MSEScore:
    target = "ret"

    def __call__(self, m, X, y):
        return float(np.mean((y - m.predict(X)) ** 2))


class LogisticModel:
    """(d) Logistic regression with standardised features; C tuned by inner temporal validation (log loss)."""

    name = "logistic"

    def __init__(self, val_years: int = 2):
        self.val_years = val_years

    def fit(self, train: pd.DataFrame, features: list[str], horizon: int) -> "LogisticModel":
        self.features = features
        make = lambda c: LogisticRegression(C=c, max_iter=2000)  # noqa: E731
        self.C, self.scores = _tune_linear(train, features, LR_C_GRID, make, _LogLossScore(), self.val_years)
        self.pipe = _linear_pipeline(make(self.C)).fit(train[features], train["y"])
        return self

    def predict(self, test: pd.DataFrame) -> Prediction:
        p = self.pipe.predict_proba(test[self.features])[:, 1]
        return Prediction(p, (p > 0.5).astype(float), np.sign(p - 0.5), np.full(len(p), np.nan), {"C": self.C})


class RidgeModel:
    """Regression counterpart of (d): ridge on standardised features, alpha tuned by inner validation (MSE)."""

    name = "ridge"

    def __init__(self, val_years: int = 2):
        self.val_years = val_years

    def fit(self, train: pd.DataFrame, features: list[str], horizon: int) -> "RidgeModel":
        self.features = features
        make = lambda a: Ridge(alpha=a)  # noqa: E731
        self.alpha, self.scores = _tune_linear(train, features, RIDGE_ALPHA_GRID, make, _MSEScore(), self.val_years)
        self.pipe = _linear_pipeline(make(self.alpha)).fit(train[features], train["ret"])
        return self

    def predict(self, test: pd.DataFrame) -> Prediction:
        r = self.pipe.predict(test[self.features])
        return Prediction(np.full(len(r), np.nan), (r > 0).astype(float), np.sign(r), r, {"alpha": self.alpha})


class LGBMModel:
    """LightGBM (binary or l2). Two hyper-parameters tuned on purged inner folds with early stopping.

    The number of rounds is the mean best iteration of the chosen config; the final model is refitted on the
    whole (purged) training window. Deterministic for a fixed seed.
    """

    def __init__(self, task: str = "binary", val_years: int = 2, tune: bool = True, params: dict | None = None):
        self.task, self.val_years, self.tune = task, val_years, tune
        self.fixed_params = params
        self.name = "lightgbm" if task == "binary" else "lightgbm_reg"
        self.target = "y" if task == "binary" else "ret"
        self.objective = {"objective": "binary", "metric": "binary_logloss"} if task == "binary" else \
            {"objective": "regression", "metric": "l2"}

    def _params(self, cfg: dict) -> dict:
        return {**LGBM_FIXED, **self.objective, **cfg}

    def _tune(self, train: pd.DataFrame) -> tuple[dict, int, dict]:
        folds = inner_folds(train, self.val_years)
        default = {"num_leaves": 4, "min_data_in_leaf": 400}
        if not folds:
            return default, 200, {}
        X, y = train[self.features], train[self.target]
        results = {}
        for nl, md in itertools.product(LGBM_GRID["num_leaves"], LGBM_GRID["min_data_in_leaf"]):
            cfg, scores, iters = {"num_leaves": nl, "min_data_in_leaf": md}, [], []
            for fit, val in folds:
                dtr = lgb.Dataset(X.iloc[fit], y.iloc[fit], free_raw_data=False)
                dva = lgb.Dataset(X.iloc[val], y.iloc[val], reference=dtr)
                b = lgb.train(self._params(cfg), dtr, LGBM_MAX_ROUNDS, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False)])
                scores.append(b.best_score["valid_0"][self.objective["metric"]])
                iters.append(b.best_iteration)
            results[(nl, md)] = (float(np.mean(scores)), int(np.mean(iters)))
        (nl, md), (_, n_iter) = min(results.items(), key=lambda kv: kv[1][0])
        return {"num_leaves": nl, "min_data_in_leaf": md}, max(n_iter, LGBM_MIN_ROUNDS), \
            {f"{k[0]}/{k[1]}": v[0] for k, v in results.items()}

    def fit(self, train: pd.DataFrame, features: list[str], horizon: int) -> "LGBMModel":
        self.features = list(features)
        if self.tune:
            self.cfg, self.n_rounds, self.scores = self._tune(train)
        else:
            p = self.fixed_params or {}
            self.cfg = {"num_leaves": p.get("num_leaves", 4), "min_data_in_leaf": p.get("min_data_in_leaf", 400)}
            self.n_rounds, self.scores = int(p.get("n_rounds", 200)), {}
        dtr = lgb.Dataset(train[self.features], train[self.target])
        self.booster = lgb.train(self._params(self.cfg), dtr, self.n_rounds)
        return self

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.features])

    def predict(self, test: pd.DataFrame) -> Prediction:
        out = self.predict_raw(test)
        info = {**self.cfg, "n_rounds": self.n_rounds}
        if self.task == "binary":
            return Prediction(out, (out > 0.5).astype(float), np.sign(out - 0.5), np.full(len(out), np.nan), info)
        return Prediction(np.full(len(out), np.nan), (out > 0).astype(float), np.sign(out), out, info)

    def gain_importance(self) -> pd.Series:
        g = self.booster.feature_importance(importance_type="gain")
        return pd.Series(g, index=self.features)
