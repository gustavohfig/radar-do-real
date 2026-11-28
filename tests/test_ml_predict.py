"""predict_latest() contract (Phase 7 -> 8): purge at the forecast date, SHAP fields, booster, daily adapter."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from ml.config import BacktestConfig
from ml.predict import predict_latest
from tests.ml_fakes import synthetic_gold

CFG = BacktestConfig(data_start="2005-01-01")
N_FULL, N_CUT = 1300, 1290


@pytest.fixture(scope="module")
def cut_gold() -> pd.DataFrame:
    """Gold rebuilt later and cut at an earlier date (ml.daily --date): the last rows have targets from the FUTURE."""
    return synthetic_gold(N_FULL, signal=0.3).iloc[:N_CUT].reset_index(drop=True)


@pytest.fixture(scope="module")
def result(cut_gold: pd.DataFrame) -> dict:
    return predict_latest((1, 5), CFG, gold=cut_gold, return_booster=True)


def test_training_rows_only_have_targets_known_at_the_forecast_date(cut_gold, result) -> None:
    fdate = cut_gold["date"].iloc[-1]
    assert result["forecast_date"] == fdate.date().isoformat()
    for h in (1, 5):
        r = result["horizons"][str(h)]
        known = int((cut_gold[f"target_date_{h}d"] <= fdate).sum())
        assert r["n_train"] == known                     # h rows purged although their targets are not NULL here
        assert pd.Timestamp(r["train_last_date"]) == cut_gold["date"].iloc[-1 - h]


def test_future_targets_do_not_change_the_forecast(cut_gold, result) -> None:
    """Scramble every target whose target_date is after the forecast date: the forecast must be identical."""
    g = cut_gold.copy()
    fdate = g["date"].iloc[-1]
    for h in (1, 5):
        fut = g[f"target_date_{h}d"] > fdate
        assert fut.sum() == h and g.loc[fut, f"target_ret_{h}d"].notna().all()
        g.loc[fut, f"target_ret_{h}d"] = -g.loc[fut, f"target_ret_{h}d"] * 50
        g.loc[fut, f"target_up_{h}d"] = g.loc[fut, f"target_ret_{h}d"] > 0
    other = predict_latest((1, 5), CFG, gold=g)
    for h in ("1", "5"):
        assert other["horizons"][h]["prob_up_lightgbm"] == result["horizons"][h]["prob_up_lightgbm"]
        assert other["horizons"][h]["train_data_sha"] == result["horizons"][h]["train_data_sha"]


def test_contributions_add_up_to_the_logit_and_are_sorted(result) -> None:
    for h in ("1", "5"):
        r = result["horizons"][h]
        p = r["prob_up_lightgbm"]
        total = sum(c["contrib"] for c in r["contributions"]) + r["contrib_bias"]
        assert total == pytest.approx(math.log(p / (1 - p)), abs=1e-6)
        mags = [abs(c["contrib"]) for c in r["contributions"]]
        assert mags == sorted(mags, reverse=True)
        assert sorted(c["feature"] for c in r["contributions"]) == sorted(r["features"])
        assert not [f for f in r["features"] if f.startswith("target_")]
        assert len(r["train_data_sha"]) == 64
        assert r["signal"] == ("alta do USD" if p > 0.5 else "queda do USD")


def test_booster_only_on_request_and_payload_is_json(cut_gold, result) -> None:
    plain = predict_latest((1,), CFG, gold=cut_gold)
    assert "booster" not in plain["horizons"]["1"]
    json.dumps(plain, allow_nan=False)                     # strict JSON (no NaN) for this fixture
    b = result["horizons"]["1"]["booster"]
    x = cut_gold[result["horizons"]["1"]["features"]].iloc[[-1]].astype(float)
    assert float(b.predict(x)[0]) == pytest.approx(result["horizons"]["1"]["prob_up_lightgbm"], abs=1e-12)
    assert plain["horizons"]["1"]["prob_up_lightgbm"] == result["horizons"]["1"]["prob_up_lightgbm"]


def test_deterministic(cut_gold, result) -> None:
    again = predict_latest((1,), CFG, gold=cut_gold)
    assert again["horizons"]["1"]["prob_up_lightgbm"] == result["horizons"]["1"]["prob_up_lightgbm"]


def test_daily_uses_predict_latest_output(cut_gold, result, monkeypatch) -> None:
    """ml.daily must store exactly what predict_latest returned (no refit, no second hash)."""
    import ml.daily as daily
    calls = []

    def spy(*a, **k):
        calls.append(1)
        return predict_latest(*a, **k)
    monkeypatch.setattr(daily, "predict_latest", spy)
    preds = daily.make_predictions(cut_gold, (1, 5), CFG)
    assert len(calls) == 1
    assert not hasattr(daily, "_lgbm_contributions")
    for p in preds:
        r = result["horizons"][str(p["horizon"])]
        assert p["train_data_sha"] == r["train_data_sha"]
        assert p["contrib_bias"] == r["contrib_bias"] and p["prob_up"] == r["prob_up_lightgbm"]
        assert json.loads(p["features_json"]) == r["features"]
        by = {c["feature"]: c["contrib"] for c in r["contributions"]}
        assert {c["feature"]: c["contrib"] for c in p["contributions"]} == by


def test_daily_trains_lightgbm_once_per_horizon(cut_gold, monkeypatch) -> None:
    import ml.daily as daily
    import ml.model as model
    n = {"fit": 0}
    orig = model.LGBMModel.fit

    def counting(self, *a, **k):
        n["fit"] += 1
        return orig(self, *a, **k)
    monkeypatch.setattr(model.LGBMModel, "fit", counting)
    daily.make_predictions(cut_gold, (1, 5), CFG)
    assert n["fit"] == 2


def test_nan_feature_value_becomes_none(cut_gold) -> None:
    """predict_latest promises a JSON-serialisable dict: a NaN feature value on the last row becomes None."""
    g = cut_gold.copy()
    g.loc[g.index[-1], "feat_b"] = np.nan
    out = predict_latest((1,), CFG, gold=g)
    vals = [c["value"] for c in out["horizons"]["1"]["contributions"] if c["feature"] == "feat_b"]
    assert vals == [None]
    json.dumps(out, allow_nan=False)
