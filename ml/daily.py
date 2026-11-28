"""Daily forecast routine (Phase 8): predict 1 and 5 business days ahead, store, resolve outcomes, explain.

    python -m ml.daily [--date AAAA-MM-DD] [--no-explain] [--dry-run] [--provider gemini|ollama|template]

Uses ml.predict.predict_latest() (Phase 7 interface), which returns, per horizon, the probabilities, the SHAP
contributions of the LightGBM (`pred_contrib=True`, log-odds, checked to add up to the logit), the bias and the
sha256 of the training rows. Tables (DuckDB, schema `forecast`):
- daily_predictions: key (as_of_date, horizon, model_version), insert-only.
- prediction_outcomes: filled when the real target appears in gold; key (as_of_date, horizon, model_version).
- explanations: see enrichment.explain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from enrichment.db import duckdb_connect
from ml.config import DB_PATH, HORIZONS, BacktestConfig
from ml.predict import predict_latest

logger = logging.getLogger("ml.daily")

PRED_TABLE = "forecast.daily_predictions"
OUTCOME_TABLE = "forecast.prediction_outcomes"

DDL = f"""
CREATE SCHEMA IF NOT EXISTS forecast;
CREATE TABLE IF NOT EXISTS {PRED_TABLE} (
    as_of_date          DATE      NOT NULL,  -- last gold date used (PTAX of D)
    horizon             INTEGER   NOT NULL,  -- business days ahead (1 or 5)
    model_version       VARCHAR   NOT NULL,  -- lgbm_<sha12 of features+params+rounds+train data+lightgbm version>
    target_date         DATE      NOT NULL,  -- from the gold calendar (target_date_{{h}}d)
    prob_up             DOUBLE    NOT NULL,  -- LightGBM P(PTAX[target] > PTAX[as_of])
    pred_up             BOOLEAN   NOT NULL,  -- prob_up > 0.5
    pred_label          VARCHAR   NOT NULL,  -- alta do USD | queda do USD
    prob_up_logistic    DOUBLE,              -- baseline (d)
    base_rate_train     DOUBLE    NOT NULL,  -- baseline (a): share of up periods in the training rows
    baseline_pred_up    BOOLEAN   NOT NULL,  -- base_rate_train > 0.5
    ptax_sell           DOUBLE,              -- PTAX of as_of_date (context for the panel)
    n_train             INTEGER   NOT NULL,
    train_last_date     DATE      NOT NULL,
    train_data_sha      VARCHAR   NOT NULL,  -- sha256 of the training rows (date, target, features)
    gold_max_date       DATE      NOT NULL,
    features_json       VARCHAR   NOT NULL,  -- feature list in model order
    lgbm_params_json    VARCHAR   NOT NULL,
    feature_snapshot    VARCHAR   NOT NULL,  -- {{feature: value at as_of_date}}
    contributions_json  VARCHAR   NOT NULL,  -- [{{feature, value, contrib}}] SHAP in log-odds, |contrib| desc
    contrib_bias        DOUBLE    NOT NULL,  -- expected value (log-odds), bias + sum(contrib) = logit(prob_up)
    top_gain_json       VARCHAR   NOT NULL,  -- predict_latest() top_features (gain share)
    created_at_utc      TIMESTAMP NOT NULL,
    PRIMARY KEY (as_of_date, horizon, model_version)
);
CREATE TABLE IF NOT EXISTS {OUTCOME_TABLE} (
    as_of_date          DATE      NOT NULL,
    horizon             INTEGER   NOT NULL,
    model_version       VARCHAR   NOT NULL,
    target_date         DATE      NOT NULL,
    prob_up             DOUBLE    NOT NULL,
    pred_up             BOOLEAN   NOT NULL,
    actual_ret          DOUBLE    NOT NULL,  -- gold target_ret_{{h}}d (log return)
    actual_up           BOOLEAN   NOT NULL,
    hit                 BOOLEAN   NOT NULL,  -- pred_up = actual_up
    base_rate_train     DOUBLE    NOT NULL,
    baseline_hit        BOOLEAN   NOT NULL,  -- (base_rate_train > 0.5) = actual_up
    prob_up_logistic    DOUBLE,
    logistic_hit        BOOLEAN,
    brier_model         DOUBLE    NOT NULL,
    brier_base_rate     DOUBLE    NOT NULL,
    brier_random_walk   DOUBLE    NOT NULL,  -- always 0.25 (P = 0.5)
    resolved_at_utc     TIMESTAMP NOT NULL,
    PRIMARY KEY (as_of_date, horizon, model_version)
);
"""

PRED_COLUMNS = ["as_of_date", "horizon", "model_version", "target_date", "prob_up", "pred_up", "pred_label",
                "prob_up_logistic", "base_rate_train", "baseline_pred_up", "ptax_sell", "n_train", "train_last_date",
                "train_data_sha", "gold_max_date", "features_json", "lgbm_params_json", "feature_snapshot",
                "contributions_json", "contrib_bias", "top_gain_json", "created_at_utc"]

OUTCOMES_SQL = f"""
INSERT OR IGNORE INTO {OUTCOME_TABLE}
SELECT p.as_of_date, p.horizon, p.model_version, p.target_date, p.prob_up, p.pred_up,
       r.actual_ret, r.actual_ret > 0, p.pred_up = (r.actual_ret > 0),
       p.base_rate_train, p.baseline_pred_up = (r.actual_ret > 0),
       p.prob_up_logistic, (p.prob_up_logistic > 0.5) = (r.actual_ret > 0),
       power(p.prob_up - (r.actual_ret > 0)::DOUBLE, 2), power(p.base_rate_train - (r.actual_ret > 0)::DOUBLE, 2),
       0.25, ?
FROM {PRED_TABLE} AS p
JOIN (
    SELECT date, 1 AS horizon, target_ret_1d AS actual_ret, target_date_1d AS target_date FROM gold.features_daily
    UNION ALL
    SELECT date, 5, target_ret_5d, target_date_5d FROM gold.features_daily
) AS r ON r.date = p.as_of_date AND r.horizon = p.horizon AND r.target_date = p.target_date
WHERE r.actual_ret IS NOT NULL
"""


# --------------------------------------------------------------------------- gold
def load_gold(db_path: Path = DB_PATH, as_of: date | None = None) -> pd.DataFrame:
    """gold.features_daily up to `as_of` (inclusive), read-only short connection; same dtypes as ml.data."""
    with duckdb_connect(db_path, read_only=True) as con:
        gold = con.execute("SELECT * FROM gold.features_daily ORDER BY date").df()
    for col in ("date", "target_date_1d", "target_date_5d"):
        gold[col] = pd.to_datetime(gold[col])
    if as_of is not None:
        gold = gold.loc[gold["date"] <= pd.Timestamp(as_of)]
    if gold.empty:
        raise ValueError(f"gold.features_daily has no rows up to {as_of}")
    return gold.sort_values("date").reset_index(drop=True)


def _clean(v: float | None) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def make_predictions(gold: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS,
                     cfg: BacktestConfig = BacktestConfig()) -> list[dict]:
    """One record per horizon for the last gold row (the as-of date)."""
    res_all = predict_latest(horizons, cfg, gold=gold)
    last = gold.iloc[-1]
    forecast_date = pd.Timestamp(last["date"])
    created = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    out = []
    for h in horizons:
        res = res_all["horizons"][str(h)]
        feats, train_sha, bias = list(res["features"]), res["train_data_sha"], float(res["contrib_bias"])
        contribs = sorted(({"feature": c["feature"], "value": _clean(c["value"]), "contrib": float(c["contrib"])}
                           for c in res["contributions"]), key=lambda r: (-abs(r["contrib"]), r["feature"]))
        values = {c["feature"]: c["value"] for c in contribs}
        values = {f: values.get(f) for f in feats}
        top_gain = [{**t, "value": _clean(t["value"])} for t in res["top_features"]]
        spec = {"features": feats, "params": res["lgbm_params"], "train_sha": train_sha, "horizon": h,
                "lightgbm": lgb.__version__}
        model_version = "lgbm_" + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
        p = float(res["prob_up_lightgbm"])
        target_date = pd.Timestamp(res["target_date"]).date()
        if target_date != pd.Timestamp(last[f"target_date_{h}d"]).date():
            raise RuntimeError("target_date of predict_latest differs from the gold calendar")
        out.append({
            "as_of_date": forecast_date.date(), "horizon": h, "model_version": model_version,
            "target_date": target_date, "prob_up": p, "pred_up": p > 0.5,
            "pred_label": "alta do USD" if p > 0.5 else "queda do USD",
            "prob_up_logistic": float(res["prob_up_logistic"]), "base_rate_train": float(res["base_rate_train"]),
            "baseline_pred_up": float(res["base_rate_train"]) > 0.5,
            "ptax_sell": _clean(last.get("ptax_sell")), "n_train": int(res["n_train"]),
            "train_last_date": pd.Timestamp(res["train_last_date"]).date(), "train_data_sha": train_sha,
            "gold_max_date": forecast_date.date(), "features_json": json.dumps(feats),
            "lgbm_params_json": json.dumps(res["lgbm_params"], sort_keys=True),
            "feature_snapshot": json.dumps(values, sort_keys=True), "contributions": contribs,
            "contributions_json": json.dumps(contribs), "contrib_bias": bias,
            "top_gain_json": json.dumps(top_gain), "created_at_utc": created,
        })
    return out


# --------------------------------------------------------------------------- storage
def _ddl(con) -> None:
    for stmt in (s.strip() for s in DDL.split(";")):
        if stmt:
            con.execute(stmt).fetchall()


def save_predictions(db_path: Path, preds: list[dict]) -> int:
    """Insert-only (idempotent on the key); returns rows inserted."""
    frame = pd.DataFrame([{c: p[c] for c in PRED_COLUMNS} for p in preds], columns=PRED_COLUMNS)
    with duckdb_connect(db_path, read_only=False) as con:
        _ddl(con)
        (before,) = con.execute(f"SELECT count(*) FROM {PRED_TABLE}").fetchall()[0]
        con.register("new_preds", frame)
        try:
            con.execute(f"INSERT OR IGNORE INTO {PRED_TABLE} SELECT {', '.join(PRED_COLUMNS)} FROM new_preds").fetchall()
        finally:
            con.unregister("new_preds")
        (after,) = con.execute(f"SELECT count(*) FROM {PRED_TABLE}").fetchall()[0]
    return int(after - before)


def update_outcomes(db_path: Path) -> int:
    """Record hit/miss for every stored prediction whose real target is now in gold; returns rows inserted."""
    with duckdb_connect(db_path, read_only=False) as con:
        _ddl(con)
        (before,) = con.execute(f"SELECT count(*) FROM {OUTCOME_TABLE}").fetchall()[0]
        con.execute(OUTCOMES_SQL, [datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)]).fetchall()
        (after,) = con.execute(f"SELECT count(*) FROM {OUTCOME_TABLE}").fetchall()[0]
        (n_mismatch,) = con.execute(f"""
            SELECT count(*) FROM {PRED_TABLE} p JOIN gold.features_daily g ON g.date = p.as_of_date
            WHERE (p.horizon = 1 AND g.target_date_1d <> p.target_date)
               OR (p.horizon = 5 AND g.target_date_5d <> p.target_date)""").fetchall()[0]
    if n_mismatch:
        logger.warning("%d stored predictions have a target_date that no longer matches the gold calendar "
                       "(not resolved)", n_mismatch)
    return int(after - before)


# --------------------------------------------------------------------------- explanation step
def _build_explainer(provider: str, no_fallback: bool, max_calls: int):
    """Provider chain + call log + cache (creates the SQLite cache file, so only called when needed)."""
    from enrichment.cache import LabelCache
    from enrichment.classifier import ProviderSlot
    from enrichment.config import Settings
    from enrichment.explain import PROMPT_VERSION, ExplainCache, Explainer, load_explain_prompt
    from enrichment.providers import GeminiProvider, OllamaProvider
    from enrichment.ratelimit import RateLimiter

    s = Settings()
    template, prompt_sha = load_explain_prompt(PROMPT_VERSION)
    slots = []
    if provider == "gemini":
        slots.append(ProviderSlot(GeminiProvider(s.gemini_model, s.gemini_timeout_s), RateLimiter(s.gemini_rpm),
                                  s.gemini_daily_budget))
    if provider == "ollama" or (provider == "gemini" and not no_fallback and s.ollama_enabled):
        slots.append(ProviderSlot(OllamaProvider(s.ollama_model, s.ollama_url, s.ollama_timeout_s),
                                  RateLimiter(s.ollama_rpm), s.ollama_daily_budget))
    explainer = Explainer(slots, LabelCache(s.cache_db), ExplainCache(s.cache_db), template, prompt_sha,
                          PROMPT_VERSION, max_calls=max_calls, max_attempts=3, backoff_base_s=s.backoff_base_s)
    return explainer, prompt_sha


def explain_predictions(preds: list[dict], gold: pd.DataFrame, db_path: Path, provider: str, no_fallback: bool,
                        max_calls: int, dry_run: bool) -> list[dict]:
    """Build payloads, explain (cache -> LLM -> template) and store; returns a summary per horizon."""
    from enrichment import explain as ex

    as_of = preds[0]["as_of_date"]
    news = ex.load_available_news(db_path, as_of, gold["date"])
    summary, explainer, prompt_sha = [], None, ""
    current_prompt_sha = ex.load_explain_prompt(ex.PROMPT_VERSION)[1]  # file read only (no SQLite)
    for pred in preds:
        payload, id_map = ex.build_payload(pred, news, ex.caveat_text(int(pred["horizon"])))
        p_sha = ex.payload_sha(payload)
        item = {"horizon": pred["horizon"], "payload": payload, "payload_sha": p_sha, "id_map": id_map}
        if dry_run:  # no LLM, no DuckDB write and no SQLite cache file
            summary.append({**item, "status": "dry-run"})
            continue
        stored_sha, retry_llm = ex.stored_explanation_state(db_path, as_of, int(pred["horizon"]),
                                                            prompt_sha=current_prompt_sha)
        if stored_sha == p_sha and not (retry_llm and provider != "none"):
            summary.append({**item, "status": "já existe (mesmo payload)", "llm_calls": 0, "written": 0})
            continue
        if explainer is None:
            explainer, prompt_sha = _build_explainer(provider, no_fallback, max_calls)
        res = explainer.explain(payload)
        written = ex.save_explanation(db_path, pred, payload, id_map, res, prompt_sha)
        summary.append({**item, "status": "gerada", "result": res, "llm_calls": res.llm_calls, "written": written})
    return summary


# --------------------------------------------------------------------------- CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Daily USD/BRL forecast (1 and 5 business days) + grounded explanation.")
    p.add_argument("--date", type=date.fromisoformat, default=None,
                   help="as-of date (default: last gold date); uses only gold rows up to it")
    p.add_argument("--horizon", type=int, nargs="+", default=list(HORIZONS))
    p.add_argument("--no-explain", action="store_true", help="predictions and outcomes only (no LLM)")
    p.add_argument("--dry-run", action="store_true", help="compute and print; no writes and no LLM calls")
    p.add_argument("--provider", choices=["gemini", "ollama", "template"], default="gemini",
                   help="first LLM provider ('template' = no LLM, deterministic text)")
    p.add_argument("--no-fallback", action="store_true", help="do not fall back to Ollama")
    p.add_argument("--max-llm-calls", type=int, default=4, help="hard cap of LLM requests in this run (default 4)")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def _print_prediction(pred: dict) -> None:
    print(f"\nh={pred['horizon']}  {pred['as_of_date']} -> {pred['target_date']}  P(alta USD)={pred['prob_up']:.4f} "
          f"({pred['pred_label']}) | logística={pred['prob_up_logistic']:.4f} | taxa base={pred['base_rate_train']:.4f} "
          f"| model_version={pred['model_version']} | n_train={pred['n_train']}")
    print(f"  bias (log-odds)={pred['contrib_bias']:+.4f}; top 6 contribuições SHAP (log-odds):")
    for c in pred["contributions"][:6]:
        print(f"    {c['feature']:<24} valor={c['value']!s:<22} contrib={c['contrib']:+.4f}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)  # keep request URLs/headers out of the log

    gold = load_gold(args.db, args.date)
    preds = make_predictions(gold, tuple(args.horizon))
    print(f"Data de referência (último dia do gold até --date): {preds[0]['as_of_date']}")
    for pred in preds:
        _print_prediction(pred)
    if not args.dry_run:
        n_pred = save_predictions(args.db, preds)
        n_out = update_outcomes(args.db)
        print(f"\n{PRED_TABLE}: {n_pred} linhas novas | {OUTCOME_TABLE}: {n_out} linhas novas")
    if args.no_explain:
        return 0
    if args.provider == "template":
        max_calls, provider = 0, "none"
    else:
        max_calls, provider = args.max_llm_calls, args.provider
    summary = explain_predictions(preds, gold, args.db, provider, args.no_fallback, max_calls, args.dry_run)
    total_calls = 0
    for s in summary:
        print(f"\n--- explicação h={s['horizon']} ({s['status']}) payload_sha={s['payload_sha'][:12]}")
        if args.dry_run:
            print(json.dumps(s["payload"], ensure_ascii=False, indent=1))
            continue
        total_calls += s.get("llm_calls", 0)
        res = s.get("result")
        if res is not None:
            o = res.output
            print(f"provider={res.provider} model={res.model} grounded={res.grounded} fallback={res.fallback_used} "
                  f"cache={res.from_cache} chamadas={res.llm_calls}")
            print(f"headline: {o.headline}\nexplanation: {o.explanation}\ncaveat: {o.caveat}")
            print(f"drivers: {[d.model_dump() for d in o.drivers]}\nnews_refs: {o.news_refs}")
            if res.attempts:
                print(f"tentativas rejeitadas/falhas: {json.dumps(res.attempts, ensure_ascii=False)}")
    if not args.dry_run:
        print(f"\nChamadas ao LLM nesta execução: {total_calls} | explicações gravadas: "
              f"{sum(s.get('written', 0) for s in summary)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
