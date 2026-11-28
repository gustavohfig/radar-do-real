"""Phase 8 daily routine: idempotent storage, outcome resolution, explainer fallback/budget/cache and secrets.

Everything runs on a temporary DuckDB/SQLite with synthetic gold and scripted providers: no Gemini call.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from enrichment.cache import CallRecord, LabelCache
from enrichment.classifier import ProviderSlot
from enrichment.explain import (
    ExplainCache,
    Explainer,
    build_payload,
    load_explain_prompt,
    save_explanation,
    stored_payload_sha,
    template_explanation,
)
from enrichment.providers import GeminiProvider, ProviderUnavailable, QuotaExhausted, TransientError
from enrichment.ratelimit import RateLimiter
from ml.config import BacktestConfig
from tests.enrichment_fakes import FakeClock, FakeProvider
from tests.ml_fakes import synthetic_gold

CFG = BacktestConfig(data_start="2005-01-01")
CAVEAT = "Aviso fixo: estimativa, não recomendação."


# --------------------------------------------------------------------------- helpers
def write_gold(db: Path, gold: pd.DataFrame) -> None:
    con = duckdb.connect(str(db))
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")
        con.register("g", gold)
        con.execute("CREATE OR REPLACE TABLE gold.features_daily AS SELECT * FROM g")
    finally:
        con.close()


def payload_from_prompt(prompt: str) -> dict:
    body = prompt.split("Dados (JSON):\n", 1)[1]
    return json.loads(body[: body.rindex("}") + 1])


def valid_answer(prompt: str) -> str:
    """A grounded answer built from the payload inside the prompt (different headline from the template)."""
    out = template_explanation(payload_from_prompt(prompt))
    return out.model_copy(update={"headline": "LLM: " + out.headline[:150]}).model_dump_json()


def invalid_answer(prompt: str) -> str:
    out = json.loads(valid_answer(prompt))
    out["explanation"] += " O dólar vai a R$ 9,99 em 31/12."
    return json.dumps(out)


def pred_record(prob: float = 0.4748, horizon: int = 1) -> dict:
    return {"as_of_date": pd.Timestamp("2026-11-26").date(), "target_date": pd.Timestamp("2026-11-27").date(),
            "horizon": horizon, "prob_up": prob, "base_rate_train": 0.4995, "ptax_sell": 5.7446,
            "model_version": "lgbm_test",
            "contributions": [{"feature": "fx_ret_1d", "value": -0.023722, "contrib": -0.0776},
                              {"feature": "real_rate_exante", "value": 8.5995, "contrib": -0.0373},
                              {"feature": "fx_dist_ma21", "value": 0.022064, "contrib": 0.0258},
                              {"feature": "vix", "value": 26.36, "contrib": -0.0145}]}


def make_explainer(tmp: Path, *providers: FakeProvider, budgets=None, max_calls: int = 4) -> Explainer:
    budgets = budgets or [1000] * len(providers)
    clock = FakeClock()
    slots = [ProviderSlot(p, RateLimiter(1000, clock=clock, sleep=clock.sleep), b) for p, b in zip(providers, budgets)]
    tpl, sha = load_explain_prompt()
    return Explainer(slots, LabelCache(tmp / "c.sqlite"), ExplainCache(tmp / "c.sqlite"), tpl, sha,
                     max_calls=max_calls, max_attempts=3, backoff_base_s=0.0, sleep=lambda s: None)


@pytest.fixture
def payload() -> dict:
    return build_payload(pred_record(), pd.DataFrame(), CAVEAT)[0]


# --------------------------------------------------------------------------- explainer
def test_valid_answer_is_used_and_cached(tmp_path, payload) -> None:
    g = FakeProvider(script=[valid_answer], default=None)
    ex = make_explainer(tmp_path, g)
    r = ex.explain(payload)
    assert (r.provider, r.grounded, r.fallback_used, r.llm_calls) == ("gemini", True, False, 1)
    assert r.output.headline.startswith("LLM:") and r.output.caveat == CAVEAT
    r2 = make_explainer(tmp_path, FakeProvider(script=[], default=None)).explain(payload)
    assert r2.from_cache and r2.llm_calls == 0 and r2.output.headline == r.output.headline


def test_two_invalid_answers_go_straight_to_template(tmp_path, payload) -> None:
    g = FakeProvider(script=[invalid_answer, invalid_answer], default=None)
    ollama = FakeProvider(name="ollama", script=[], default=None)     # must NOT be called
    r = make_explainer(tmp_path, g, ollama).explain(payload)
    assert r.provider == "template" and r.fallback_used and r.grounded and r.llm_calls == 2
    assert g.calls == 2 and ollama.calls == 0
    assert "REJEITADA" in g.prompts[1] and "9,99" in g.prompts[1]          # retry carries the errors
    assert len(r.attempts) == 2 and all("errors" in a for a in r.attempts)


def test_invalid_then_valid_and_caveat_replaced(tmp_path, payload) -> None:
    def paraphrased(prompt: str) -> str:
        d = json.loads(valid_answer(prompt))
        d["caveat"] = "Cuidado: é só uma estimativa."
        return json.dumps(d)
    g = FakeProvider(script=[invalid_answer, paraphrased], default=None)
    r = make_explainer(tmp_path, g).explain(payload)
    assert r.provider == "gemini" and r.llm_calls == 2 and r.output.caveat == CAVEAT and len(r.attempts) == 1


@pytest.mark.parametrize("exc", [QuotaExhausted("daily"), ProviderUnavailable("no key")])
def test_unusable_provider_falls_back_to_next_then_template(tmp_path, payload, exc) -> None:
    g = FakeProvider(unavailable=exc if isinstance(exc, ProviderUnavailable) else None,
                     script=[exc], default=None)
    ollama = FakeProvider(name="ollama", script=[valid_answer], default=None)
    r = make_explainer(tmp_path, g, ollama).explain(payload)
    assert r.provider == "ollama" and r.grounded
    g2 = FakeProvider(unavailable=ProviderUnavailable("no key"), default=None)
    r2 = make_explainer(tmp_path / "x", g2).explain(payload)
    assert r2.provider == "template" and r2.llm_calls == 0 and r2.fallback_used


def test_run_cap_counts_retries(tmp_path, payload) -> None:
    g = FakeProvider(script=[TransientError("503"), TransientError("503"), valid_answer], default=None)
    r = make_explainer(tmp_path, g, max_calls=2).explain(payload)
    assert r.provider == "template" and g.calls == 2 and r.llm_calls == 2
    g3 = FakeProvider(script=[TransientError("503"), TransientError("503"), valid_answer], default=None)
    r3 = make_explainer(tmp_path / "b", g3, max_calls=4).explain(payload)
    assert r3.provider == "gemini" and r3.llm_calls == 3


def test_cap_reached_between_rounds_gives_template(tmp_path, payload) -> None:
    g = FakeProvider(script=[invalid_answer], default=None)
    r = make_explainer(tmp_path, g, max_calls=1).explain(payload)
    assert r.provider == "template" and g.calls == 1 and r.llm_calls == 1


def test_daily_budget_is_shared_with_classification(tmp_path, payload) -> None:
    log = LabelCache(tmp_path / "c.sqlite")
    for _ in range(3):
        log.log_call(CallRecord("gemini", "m", "classify_v1", 25, 1, 1, 2, 0.1, "ok"))
    g = FakeProvider(script=[], default=None)
    r = make_explainer(tmp_path, g, budgets=[3]).explain(payload)
    assert r.provider == "template" and g.calls == 0
    assert any("budget" in a.get("error", "") for a in r.attempts)


def test_api_key_never_in_attempts_or_stored_row(tmp_path, payload) -> None:
    secret = "AIzaSyFAKE-secret-123"

    class BoomModels:
        def generate_content(self, **kw):
            raise RuntimeError(f"connection reset https://x/v1?key={secret} api_key={secret}")

    class Client:
        models = BoomModels()

    gem = GeminiProvider("gemini-test", api_key=secret, client=Client())
    clock = FakeClock()
    tpl, sha = load_explain_prompt()
    ex = Explainer([ProviderSlot(gem, RateLimiter(1000, clock=clock, sleep=clock.sleep), 100)],
                   LabelCache(tmp_path / "c.sqlite"), ExplainCache(tmp_path / "c.sqlite"), tpl, sha,
                   max_calls=4, max_attempts=3, backoff_base_s=0.0, sleep=lambda s: None)
    r = ex.explain(payload)
    assert r.provider == "template"
    dumped = json.dumps(r.attempts) + json.dumps(payload) + repr(gem)
    assert secret not in dumped
    db = tmp_path / "r.duckdb"
    save_explanation(db, pred_record(), payload, {}, r, sha)
    con = duckdb.connect(str(db), read_only=True)
    try:
        row = con.execute("SELECT * FROM forecast.explanations").fetchall()
    finally:
        con.close()
    assert secret not in str(row)


# --------------------------------------------------------------------------- daily storage
@pytest.fixture(scope="module")
def gold_pair():
    """(live gold at the as-of date: future targets NULL, gold 10 business days later)."""
    full = synthetic_gold(1300, signal=0.3)
    cut = full.iloc[:1290].copy()
    as_of = cut["date"].iloc[-1]
    for h in (1, 5):
        fut = cut[f"target_date_{h}d"] > as_of
        cut.loc[fut, [f"target_ret_{h}d", f"target_up_{h}d"]] = None
    return cut.reset_index(drop=True), full.copy()


@pytest.fixture(scope="module")
def preds(gold_pair):
    from ml.daily import make_predictions
    return make_predictions(gold_pair[0].reset_index(drop=True), (1, 5), CFG)


def test_predictions_insert_only_and_outcomes_resolve_once(tmp_path, gold_pair, preds) -> None:
    from ml.daily import load_gold, save_predictions, update_outcomes
    db = tmp_path / "radar.duckdb"
    cut, full = gold_pair
    write_gold(db, cut)
    assert len(load_gold(db)) == len(cut)
    assert save_predictions(db, preds) == 2
    assert save_predictions(db, preds) == 0
    assert update_outcomes(db) == 0                     # targets of the as-of date not in gold yet
    write_gold(db, full)                                # later: the gold gains 10 days
    assert update_outcomes(db) == 2
    assert update_outcomes(db) == 0
    con = duckdb.connect(str(db), read_only=True)
    try:
        rows = con.execute("SELECT o.horizon, o.hit, o.pred_up, o.actual_up, o.actual_ret, o.brier_random_walk "
                           "FROM forecast.prediction_outcomes o ORDER BY horizon").fetchall()
        n_pk = con.execute("SELECT count(*) FROM forecast.daily_predictions").fetchone()[0]
    finally:
        con.close()
    assert n_pk == 2
    as_of = cut["date"].iloc[-1]
    for h, hit, pred_up, actual_up, ret, b in rows:
        real = float(full.loc[full["date"] == as_of, f"target_ret_{h}d"].iloc[0])
        assert ret == pytest.approx(real) and actual_up == (real > 0) and hit == (pred_up == actual_up) and b == 0.25


def test_outcome_not_resolved_when_gold_calendar_changes(tmp_path, gold_pair, preds) -> None:
    from ml.daily import save_predictions, update_outcomes
    db = tmp_path / "radar.duckdb"
    cut, full = gold_pair
    write_gold(db, cut)
    save_predictions(db, preds)
    moved = full.copy()
    as_of = cut["date"].iloc[-1]
    moved.loc[moved["date"] == as_of, "target_date_1d"] += pd.Timedelta(days=1)
    write_gold(db, moved)
    assert update_outcomes(db) == 1                     # only h=5 resolves


def test_predictions_have_versioned_key_and_sha(preds) -> None:
    for p in preds:
        assert p["model_version"].startswith("lgbm_") and len(p["model_version"]) == 17
        assert p["pred_up"] == (p["prob_up"] > 0.5)
        json.loads(p["contributions_json"]); json.loads(p["feature_snapshot"]); json.loads(p["top_gain_json"])
    assert preds[0]["model_version"] != preds[1]["model_version"]


def test_explain_predictions_second_run_makes_no_call(tmp_path, monkeypatch, gold_pair, preds) -> None:
    """End-to-end explain step with a scripted 'Gemini': run 1 writes 2 rows with 2 calls, run 2 makes 0 calls."""
    import enrichment.config as cfg_mod
    import enrichment.providers as prov
    from ml import daily

    db = tmp_path / "radar.duckdb"
    write_gold(db, gold_pair[0])
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_FALLBACK_OLLAMA", "false")
    fake = FakeProvider(default=valid_answer)
    monkeypatch.setattr(prov, "GeminiProvider", lambda *a, **k: fake)
    monkeypatch.setattr("enrichment.explain.caveat_text", lambda h, metrics_path=None: CAVEAT)
    s1 = daily.explain_predictions(preds, gold_pair[0], db, "gemini", True, 4, False)
    assert [s["written"] for s in s1] == [1, 1] and fake.calls == 2
    assert all(s["result"].provider == "gemini" for s in s1)
    s2 = daily.explain_predictions(preds, gold_pair[0], db, "gemini", True, 4, False)
    assert fake.calls == 2 and all(s["llm_calls"] == 0 and s["written"] == 0 for s in s2)
    sha = stored_payload_sha(db, preds[0]["as_of_date"], 1)
    assert sha == s1[0]["payload_sha"]
    assert cfg_mod.Settings().cache_db.parent == tmp_path / "cache"


@pytest.mark.parametrize("msg, expected", [
    ("IO Error: Could not set lock on file", True),
    ("O arquivo já está sendo usado por outro processo.", True),
    ("The process cannot access the file because it is being used by another process", True),
    ("Catalog Error: Table with name x does not exist", False),
])
def test_is_lock_error_recognises_portuguese_windows_message(msg, expected) -> None:
    from enrichment.db import _is_lock_error
    assert _is_lock_error(Exception(msg)) is expected


# --------------------------------------------------------------------------- re-explanation rules
@pytest.fixture
def explain_env(tmp_path, monkeypatch, gold_pair):
    """explain_predictions wired to a swappable scripted 'Gemini' (holder['p']) on a temp DuckDB/SQLite."""
    import enrichment.providers as prov
    db = tmp_path / "radar.duckdb"
    write_gold(db, gold_pair[0])
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_FALLBACK_OLLAMA", "false")
    holder = {"p": None}
    monkeypatch.setattr(prov, "GeminiProvider", lambda *a, **k: holder["p"])
    monkeypatch.setattr("enrichment.explain.caveat_text", lambda h, metrics_path=None: CAVEAT)
    return db, holder


def _run(db, gold, preds, provider="gemini", max_calls=4):
    from ml import daily
    return daily.explain_predictions(preds[:1], gold, db, provider, True, max_calls, False)


def _stored(db):
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute("SELECT provider, fallback_used, prompt_sha, headline FROM forecast.explanations").fetchall()
    finally:
        con.close()


def test_template_from_provider_failure_is_retried(explain_env, gold_pair, preds) -> None:
    db, holder = explain_env
    holder["p"] = FakeProvider(unavailable=ProviderUnavailable("no key"), default=None)
    s1 = _run(db, gold_pair[0], preds)
    assert s1[0]["result"].provider == "template" and _stored(db)[0][0] == "template"
    holder["p"] = FakeProvider(default=valid_answer)
    s2 = _run(db, gold_pair[0], preds)
    assert s2[0]["status"] == "gerada" and holder["p"].calls == 1 and _stored(db)[0][0] == "gemini"
    s3 = _run(db, gold_pair[0], preds)
    assert s3[0]["llm_calls"] == 0 and holder["p"].calls == 1


def test_template_from_run_cap_is_retried(explain_env, gold_pair, preds) -> None:
    db, holder = explain_env
    holder["p"] = FakeProvider(default=valid_answer)
    _run(db, gold_pair[0], preds, max_calls=0)
    assert _stored(db)[0][0] == "template" and holder["p"].calls == 0
    _run(db, gold_pair[0], preds)
    assert _stored(db)[0][0] == "gemini" and holder["p"].calls == 1


def test_template_from_two_rejections_is_kept(explain_env, gold_pair, preds) -> None:
    db, holder = explain_env
    holder["p"] = FakeProvider(script=[invalid_answer, invalid_answer], default=None)
    _run(db, gold_pair[0], preds)
    assert _stored(db)[0][0] == "template"
    holder["p"] = FakeProvider(default=valid_answer)
    s2 = _run(db, gold_pair[0], preds)
    assert s2[0]["llm_calls"] == 0 and holder["p"].calls == 0 and _stored(db)[0][0] == "template"


def test_new_prompt_forces_a_new_explanation(explain_env, gold_pair, preds, monkeypatch) -> None:
    import enrichment.explain as ex
    db, holder = explain_env
    holder["p"] = FakeProvider(script=[invalid_answer, invalid_answer], default=None)
    _run(db, gold_pair[0], preds)                      # template kept by rejections...
    old_sha = _stored(db)[0][2]
    orig = ex.load_explain_prompt
    monkeypatch.setattr(ex, "load_explain_prompt",
                        lambda v=ex.PROMPT_VERSION: (orig(v)[0] + "\n", "newpromptsha"))
    holder["p"] = FakeProvider(default=valid_answer)
    _run(db, gold_pair[0], preds)                      # ...but a new prompt text tries the LLM again
    prov, _, sha, _ = _stored(db)[0]
    assert prov == "gemini" and sha == "newpromptsha" != old_sha and holder["p"].calls == 1


def test_provider_template_repeated(explain_env, gold_pair, preds) -> None:
    """--provider template: never calls the LLM; the 2nd run with the same payload writes nothing."""
    db, holder = explain_env
    holder["p"] = FakeProvider(default=None)
    s1 = _run(db, gold_pair[0], preds, provider="none", max_calls=0)
    s2 = _run(db, gold_pair[0], preds, provider="none", max_calls=0)
    assert s1[0]["written"] == 1 and s1[0]["result"].provider == "template" and holder["p"].calls == 0
    assert s2[0]["written"] == 0 and s2[0]["llm_calls"] == 0


def test_rejection_then_provider_failure_is_retried(explain_env, gold_pair, preds) -> None:
    """Only the LAST attempt decides: round 1 rejected, round 2 failed (5xx x3, no daily quota) -> retried."""
    db, holder = explain_env
    holder["p"] = FakeProvider(script=[invalid_answer] + [TransientError("503")] * 3, default=None)
    _run(db, gold_pair[0], preds)
    assert _stored(db)[0][0] == "template"
    holder["p"] = FakeProvider(default=valid_answer)
    _run(db, gold_pair[0], preds)
    assert _stored(db)[0][0] == "gemini" and holder["p"].calls == 1


def test_daily_quota_429_skips_the_provider_for_the_rest_of_the_day(explain_env, gold_pair, preds) -> None:
    """A daily-quota 429 is logged; later runs of the same Pacific day skip Gemini without a request."""
    db, holder = explain_env
    holder["p"] = FakeProvider(script=[QuotaExhausted("daily")], default=None)
    _run(db, gold_pair[0], preds)
    assert holder["p"].calls == 1 and _stored(db)[0][0] == "template"
    holder["p"] = FakeProvider(default=valid_answer)
    s2 = _run(db, gold_pair[0], preds)
    assert holder["p"].calls == 0 and _stored(db)[0][0] == "template" and s2[0]["llm_calls"] == 0
