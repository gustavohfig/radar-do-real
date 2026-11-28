"""Baselines fitted on train only, fair comparison (common rows, best baseline ex post), metrics and strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ml import metrics as M
from ml.baselines import ConstantRate, Momentum, RandomWalk
from ml.config import BacktestConfig
from ml.evaluation import common_frame, compare_to_baselines


def _train(y, r, s):
    return pd.DataFrame({"y": np.asarray(y, float), "ret": np.asarray(r, float), "fx_ret_1d": np.asarray(s, float)})


def test_constant_rate_and_random_walk_use_only_train() -> None:
    tr = _train([1, 1, 1, 0], [0.1, 0.2, 0.1, -0.1], [0, 0, 0, 0])
    te = _train([0] * 3, [-1] * 3, [0] * 3)
    pc = ConstantRate().fit(tr, [], 1).predict(te)
    assert np.allclose(pc.prob, 0.75) and np.all(pc.cls == 1) and np.all(pc.signal == 1)
    pr = RandomWalk().fit(tr, [], 1).predict(te)
    assert np.allclose(pr.prob, 0.5) and np.all(pr.signal == 0) and np.all(pr.ret_hat == 0) and np.all(pr.cls == 1)


def test_momentum_laplace_and_sign() -> None:
    tr = _train([1, 1, 0, 0, 1], [1, 1, -1, -1, 1], [0.1, 0.2, -0.1, -0.3, np.nan])
    m = Momentum("fx_ret_1d").fit(tr, [], 1)
    assert m.p_by_sign[1.0] == pytest.approx(3 / 4)     # (2 + 1) / (2 + 2)
    assert m.p_by_sign[-1.0] == pytest.approx(1 / 4)
    out = m.predict(_train([0, 0], [0, 0], [0.5, -0.5]))
    assert list(out.signal) == [1, -1] and list(out.cls) == [1, 0]


def test_auc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300).astype(float)
    p = np.round(rng.random(300), 1)
    assert M.auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_strategy_tranches_and_cost() -> None:
    s = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1], float)
    r = np.full(10, 0.01)
    expo = M.strategy_returns(s, np.ones(10), 5, 0.0)
    assert np.allclose(expo, [0.2, 0.4, 0.6, 0.8, 1.0, 0.6, 0.2, -0.2, -0.6, -1.0])
    assert np.all(np.abs(expo) <= 1)
    net = M.strategy_returns(s, r, 5, 10.0)
    turnover = np.abs(np.diff(expo, prepend=0.0))
    assert np.allclose(net, expo * 0.01 - 10e-4 * turnover)
    assert np.allclose(M.strategy_returns(s, r, 1, 0.0), s * 0.01)


def test_dm_degenerate_constant_difference_returns_half() -> None:
    """Documents current behaviour: zero-variance loss difference -> stat 0 -> p = 0.5 (even if b always wins)."""
    a = np.full(100, 0.7)
    assert M.diebold_mariano(a, a - 0.01, 1)["p_value_one_sided"] == 0.5


def test_dm_sign_convention() -> None:
    rng = np.random.default_rng(1)
    worse = 0.70 + rng.normal(0, 0.01, 2000)
    better = worse - 0.01 + rng.normal(0, 0.01, 2000)
    assert M.diebold_mariano(worse, better, 1)["p_value_one_sided"] < 0.01   # b better -> small p
    assert M.diebold_mariano(better, worse, 1)["p_value_one_sided"] > 0.99


def _preds(models: dict[str, np.ndarray], y: np.ndarray) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=len(y))
    return pd.concat([pd.DataFrame({"date": dates, "model": k, "prob": v, "y": y}) for k, v in models.items()])


def test_common_frame_keeps_only_rows_predicted_by_all() -> None:
    y = np.array([1, 0, 1, 0], float)
    df = _preds({"a": np.full(4, 0.5), "b": np.full(4, 0.5)}, y)
    df = df.loc[~((df["model"] == "b") & (df["date"] == df["date"].min()))]
    out = common_frame(df)
    assert out.groupby("model").size().tolist() == [3, 3]


def test_best_baseline_is_picked_ex_post_and_sign_is_model_better_positive() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random(600) > 0.5).astype(float)
    good = np.clip(np.where(y == 1, 0.6, 0.4) + rng.normal(0, 0.03, 600), 0.01, 0.99)
    models = {"random_walk": np.full(600, 0.5), "base_rate": np.full(600, 0.9), "logistic": np.full(600, 0.45),
              "lightgbm": good}
    cfg = BacktestConfig(n_boot=200)
    res = compare_to_baselines(_preds(models, y), cfg, 1)
    best = [k for k, v in res["log_loss"].items() if v["is_best_baseline"]]
    assert best == ["random_walk"]
    rw = res["log_loss"]["random_walk"]
    assert rw["diff_ci95"][0] > 0 and rw["p_value_one_sided"] < 0.05
