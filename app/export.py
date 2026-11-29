"""Export small, stable files for the public dashboard (site_data/).

Reads the DuckDB in read-only mode (short connection, retry on lock), the backtest metrics and the LLM eval,
and writes latest.json, history.parquet, ptax.parquet, backtest.json, news.parquet and meta.json.
Re-running with the same inputs produces byte-identical files (meta.json keeps the previous export time when
the content hash did not change). No secrets are read or written.

Usage: python -m app.export [--db data/radar.duckdb] [--out site_data]
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import logging
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from enrichment.db import duckdb_connect, table_exists
from ml.news import CUTOFF_HOUR_BRT  # PTAX publication hour, same anchor as dbt's available_date

logger = logging.getLogger("app.export")

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
DEFAULT_DB = ROOT / "data" / "radar.duckdb"
DEFAULT_OUT = ROOT / "site_data"
DEFAULT_METRICS = ROOT / "data" / "ml" / "metrics_latest.json"
DEFAULT_EVAL = ROOT / "eval" / "results" / "llm_eval_classify_v1.json"
PTAX_YEARS = 3
NEWS_LIMIT = 200
NEWS_MIN_CONF = 0.7  # same thresholds as the explanation payload (ml/README_daily.md)
NEWS_MIN_REL = 0.7

MODEL_LABELS = {
    "base_rate": "(a) taxa base",
    "random_walk": "(b) random walk",
    "momentum_1d": "(c) momentum 1d",
    "momentum_5d": "(c) momentum 5d",
    "logistic": "(d) logística",
    "lightgbm": "LightGBM",
}


# ---------------------------------------------------------------- helpers

def _iso(ts: Any) -> str | None:
    """ISO-8601 UTC string ('...Z') for a naive-UTC timestamp, or None."""
    if ts is None or (isinstance(ts, float) and math.isnan(ts)) or pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(d: Any) -> str | None:
    """'AAAA-MM-DD' for a date-like value, or None."""
    if d is None or pd.isna(d):
        return None
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def _num(x: Any, nd: int = 6) -> float | None:
    """Rounded float (JSON-safe), or None for missing/NaN."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _ci(v: Any, nd: int = 6) -> list[float | None] | None:
    return [_num(v[0], nd), _num(v[1], nd)] if isinstance(v, (list, tuple)) and len(v) == 2 else None


def _loads(s: Any, default: Any) -> Any:
    if not isinstance(s, str) or not s:
        return default
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return default


def _df(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    return con.execute(sql, params or []).df()


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    rows = con.execute(sql).fetchall()
    return rows[0][0] if rows else None


# ---------------------------------------------------------------- forecasts

PRED_COLS = ("as_of_date, horizon, model_version, target_date, prob_up, pred_up, pred_label, prob_up_logistic, "
             "base_rate_train, baseline_pred_up, ptax_sell, n_train, train_last_date, created_at_utc")
OUT_COLS = ("actual_ret, actual_up, hit, baseline_hit, logistic_hit, brier_model, brier_base_rate, "
            "brier_random_walk, resolved_at_utc")


def _model_match(features_json: Any, current: frozenset[str] | None) -> bool | None:
    """True if the prediction used the feature set of the official backtest (None when unknown)."""
    if not current:
        return None
    feats = _loads(features_json, None)
    if not isinstance(feats, list) or not feats:
        return None
    return frozenset(feats) == current


def business_days(con: duckdb.DuckDBPyConnection) -> list[date]:
    """BR business days from silver.calendar_br (empty when the table is missing)."""
    if not table_exists(con, "silver.calendar_br"):
        return []
    return [r[0] for r in con.execute(
        "SELECT date FROM silver.calendar_br WHERE is_business_day ORDER BY date").fetchall()]


def next_business_day(d: date, bdays: list[date]) -> date:
    """First BR business day after `d` (calendar_br, else Monday-Friday)."""
    i = bisect.bisect_right(bdays, d)
    if bdays and i < len(bdays):
        return bdays[i]
    return (pd.Timestamp(d) + pd.offsets.BDay(1)).date()


def load_history(con: duckdb.DuckDBPyConnection, current_features: frozenset[str] | None = None) -> pd.DataFrame:
    """All predictions with their outcome.

    `model_matches_backtest`: the prediction used the feature set of the official backtest (metrics_latest.json).
    `is_current`: per (as_of_date, horizon), the row of the current model when there is one, else the newest row.
    `is_retroactive`: not created (BRT) strictly before 13h of the next business day, when the h=1 target PTAX
    is published, i.e. not a live forecast.
    """
    if not table_exists(con, "forecast.daily_predictions"):
        return pd.DataFrame()
    has_out = table_exists(con, "forecast.prediction_outcomes")
    join = (f"LEFT JOIN (SELECT as_of_date, horizon, model_version, {OUT_COLS} FROM forecast.prediction_outcomes) o "
            "USING (as_of_date, horizon, model_version)") if has_out else ""
    out_sel = OUT_COLS if has_out else ", ".join(f"NULL AS {c.strip()}" for c in OUT_COLS.split(","))
    feat_col = ("features_json" if "features_json" in
                {r[0] for r in con.execute("DESCRIBE forecast.daily_predictions").fetchall()} else "NULL")
    sql = f"""
        SELECT p.*, {out_sel}
        FROM (SELECT {PRED_COLS}, {feat_col} AS features_json FROM forecast.daily_predictions) p {join}
        ORDER BY as_of_date, horizon, created_at_utc, model_version"""
    df = _df(con, sql)
    for c in ("as_of_date", "target_date", "train_last_date"):
        df[c] = pd.to_datetime(df[c]).dt.date
    df["model_matches_backtest"] = pd.array([_model_match(f, current_features) for f in df["features_json"]],
                                            dtype="boolean")
    rank = df.assign(_m=df["model_matches_backtest"].fillna(False).astype(bool)).sort_values(
        ["as_of_date", "horizon", "_m", "created_at_utc", "model_version"],
        ascending=[True, True, False, False, True])
    first = rank.groupby(["as_of_date", "horizon"], sort=False).head(1).index
    df["is_current"] = df.index.isin(first)
    df["resolved"] = df["hit"].notna()
    bdays = business_days(con)
    created_brt = (pd.to_datetime(df["created_at_utc"]).dt.tz_localize("UTC")
                   .dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None))
    df["live_deadline"] = [next_business_day(d, bdays) for d in df["as_of_date"]]
    # live only if created before the PTAX (13h BRT) of the next business day: after that the h=1 target is public
    cutoff = [pd.Timestamp(dl) + pd.Timedelta(hours=CUTOFF_HOUR_BRT) for dl in df["live_deadline"]]
    df["is_retroactive"] = [bool(not (c < co)) for c, co in zip(created_brt, cutoff)]
    return df


def load_explanations(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    if not table_exists(con, "forecast.explanations"):
        return pd.DataFrame()
    return _df(con, """
        SELECT as_of_date, horizon, prompt_version, model_version, headline, explanation, drivers_json,
               news_refs_json, caveat, provider, model, grounded, fallback_used, payload_json, created_at_utc
        FROM forecast.explanations ORDER BY created_at_utc""")


def _drivers(expl: pd.Series) -> list[dict]:
    """Drivers with their lay label taken from the grounded payload."""
    payload = _loads(expl.get("payload_json"), {})
    fatores = {f.get("feature"): f for f in payload.get("fatores", []) if isinstance(f, dict)}
    out = []
    for d in _loads(expl.get("drivers_json"), []):
        if isinstance(d, dict):
            f = fatores.get(d.get("feature"), {})
            out.append({"feature": d.get("feature"), "label": f.get("rotulo") or d.get("feature"),
                        "valor": d.get("valor"), "efeito": d.get("efeito"),
                        "weight": f.get("peso_no_modelo")})  # share of |SHAP| among the payload factors ("17%")
    return out


def _pick_explanation(expl: pd.DataFrame, row: pd.Series) -> pd.Series | None:
    if expl.empty:
        return None
    m = expl[(pd.to_datetime(expl["as_of_date"]).dt.date == row["as_of_date"]) & (expl["horizon"] == row["horizon"])]
    if m.empty:
        return None
    same = m[m["model_version"] == row["model_version"]]
    return (same if not same.empty else m).sort_values("created_at_utc").iloc[-1]


def _feature_diff(features_json: Any, current: frozenset[str] | None) -> dict | None:
    """Features the prediction used beyond / short of the official backtest (None when unknown)."""
    feats = _loads(features_json, None)
    if not current or not isinstance(feats, list) or not feats:
        return None
    return {"extra": sorted(set(feats) - current), "missing": sorted(current - set(feats))}


def build_latest(hist: pd.DataFrame, expl: pd.DataFrame, current_features: frozenset[str] | None = None) -> dict:
    """Newest forecast per horizon (current model) with its explanation."""
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "generated_at_utc": None, "as_of_date": None,
                           "ptax_sell": None, "horizons": {}}
    if hist.empty:
        return out
    stamps = []
    cur = hist[hist["is_current"]]
    for h in sorted(cur["horizon"].unique()):
        row = cur[cur["horizon"] == h].sort_values(["as_of_date", "created_at_utc"]).iloc[-1]
        e = _pick_explanation(expl, row)
        p = _num(row["prob_up"])
        item = {
            "horizon": int(h), "as_of_date": _day(row["as_of_date"]), "target_date": _day(row["target_date"]),
            "model_version": row["model_version"], "prob_up": p, "prob_down": _num(1 - p) if p is not None else None,
            "pred_up": bool(row["pred_up"]), "pred_label": row["pred_label"],
            "base_rate_train": _num(row["base_rate_train"]), "baseline_pred_up": bool(row["baseline_pred_up"]),
            "prob_up_logistic": _num(row["prob_up_logistic"]), "ptax_sell": _num(row["ptax_sell"], 4),
            "n_train": int(row["n_train"]), "train_last_date": _day(row["train_last_date"]),
            "created_at_utc": _iso(row["created_at_utc"]), "is_retroactive": bool(row["is_retroactive"]),
            "model_matches_backtest": (None if pd.isna(row["model_matches_backtest"])
                                       else bool(row["model_matches_backtest"])),
            "feature_diff": _feature_diff(row.get("features_json"), current_features),
            "explanation": None,
        }
        stamps.append(row["created_at_utc"])
        if e is not None:
            item["explanation"] = {
                "headline": e["headline"], "text": e["explanation"], "drivers": _drivers(e),
                "news_refs": _loads(e["news_refs_json"], []), "caveat": e["caveat"],
                "provider": e["provider"], "model": e["model"], "grounded": bool(e["grounded"]),
                "fallback_used": bool(e["fallback_used"]), "prompt_version": e["prompt_version"],
                "model_version": e["model_version"], "created_at_utc": _iso(e["created_at_utc"]),
            }
            stamps.append(e["created_at_utc"])
        out["horizons"][str(int(h))] = item
    out["as_of_date"] = max(v["as_of_date"] for v in out["horizons"].values())
    out["ptax_sell"] = next((v["ptax_sell"] for v in out["horizons"].values()
                             if v["as_of_date"] == out["as_of_date"]), None)
    out["generated_at_utc"] = _iso(max(stamps))  # data-derived, so re-runs are byte-identical
    return out


# ---------------------------------------------------------------- ptax and news

def load_ptax(con: duckdb.DuckDBPyConnection, years: int = PTAX_YEARS) -> pd.DataFrame:
    """Daily PTAX (sell/buy) for the last `years` years before the latest observation."""
    if not table_exists(con, "silver.bcb_ptax"):
        return pd.DataFrame(columns=["date", "ptax_sell", "ptax_buy"])
    last = _scalar(con, "SELECT max(date) FROM silver.bcb_ptax")
    start = (pd.Timestamp(last) - pd.DateOffset(years=years)).date()
    df = _df(con, """SELECT date, ptax_sell, ptax_buy FROM silver.bcb_ptax
                     WHERE date >= ? AND NOT coalesce(is_dec31_repeat, false) ORDER BY date""", [start])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def load_news(con: duckdb.DuckDBPyConnection, used_ids: set[str], limit: int = NEWS_LIMIT) -> pd.DataFrame:
    """Most recent labeled news (newest label per item) with the eligibility and 'used' flags."""
    if not (table_exists(con, "enrichment.news_labels") and table_exists(con, "bronze.news")):
        return pd.DataFrame()
    df = _df(con, """
        WITH l AS (SELECT *, row_number() OVER (PARTITION BY news_id ORDER BY labeled_at_utc DESC, prompt_version DESC) rn
                   FROM enrichment.news_labels),
             n AS (SELECT *, row_number() OVER (PARTITION BY news_id ORDER BY loaded_at DESC) rn FROM bronze.news)
        SELECT n.news_id, n.published_at_utc, n.published_precision, n.title, n.publisher, n.domain, n.url,
               n.source, l.topic, l.direction_brl, l.confidence, l.relevance, l.horizon, l.rationale,
               l.prompt_version, l.provider, l.model, l.labeled_at_utc
        FROM l JOIN n ON n.news_id = l.news_id AND n.rn = 1
        WHERE l.rn = 1
        ORDER BY n.published_at_utc DESC, n.news_id
        LIMIT ?""", [limit])
    df["url"] = df["url"].where(df["url"].str.match(r"^https?://", na=False), None)  # no javascript:/data: links
    df["eligible"] = (df["confidence"] >= NEWS_MIN_CONF) & (df["relevance"] >= NEWS_MIN_REL)
    df["used_in_explanation"] = df["news_id"].isin(used_ids)
    return df


# ---------------------------------------------------------------- backtest

def _model_row(key: str, m: dict) -> dict:
    ci = m.get("ci95", {})
    s3 = m.get("strategy", {}).get("3bps", {})
    return {"model": key, "label": MODEL_LABELS.get(key, key),
            "accuracy": _num(m.get("accuracy")), "accuracy_ci95": _ci(ci.get("accuracy")),
            "roc_auc": _num(m.get("roc_auc")), "roc_auc_ci95": _ci(ci.get("roc_auc")),
            "brier": _num(m.get("brier")), "brier_ci95": _ci(ci.get("brier")),
            "log_loss": _num(m.get("log_loss")), "log_loss_ci95": _ci(ci.get("log_loss")),
            "ann_return_3bps": _num(s3.get("ann_return")), "sharpe_3bps": _num(s3.get("sharpe")),
            "sharpe_3bps_ci95": _ci(s3.get("sharpe_ci95"))}


def _vs_best(vs: dict) -> dict:
    """LightGBM vs the best baseline per loss (diff = baseline - LightGBM; > 0 favours LightGBM)."""
    out = {}
    for loss, refs in vs.items():
        best = next(((k, v) for k, v in refs.items() if v.get("is_best_baseline")), None)
        if best is None:
            continue
        k, v = best
        lo, hi = (v.get("diff_ci95") or [None, None])
        beats = lo is not None and lo > 0
        worse = hi is not None and hi < 0
        out[loss] = {"baseline": k, "baseline_label": MODEL_LABELS.get(k, k),
                     "baseline_loss": _num(v.get("baseline_loss")), "model_loss": _num(v.get("model_loss")),
                     "diff": _num(v.get("mean_diff")), "diff_ci95": _ci(v.get("diff_ci95")),
                     "p_bootstrap": _num(v.get("bootstrap_p_one_sided")), "dm_stat": _num(v.get("dm_stat")),
                     "p_dm": _num(v.get("p_value_one_sided")),
                     "verdict": "melhor" if beats else ("pior" if worse else "empate")}
    return out


def _summary_pt(h: int, vs: dict) -> str:
    ll = vs.get("log_loss", {})
    v = ll.get("verdict")
    hl = "1 dia útil" if h == 1 else f"{h} dias úteis"
    base = ll.get("baseline_label", "o melhor baseline")
    if v == "melhor":
        return f"Em {hl}, o LightGBM supera {base} com significância estatística."
    if v == "pior":
        return f"Em {hl}, o LightGBM é significativamente pior que {base}."
    return f"Em {hl}, o LightGBM empata com {base}: não há evidência de que preveja melhor."


def build_backtest(metrics: dict | None, llm_eval: dict | None, metrics_name: str) -> dict:
    """Small summary of metrics_latest.json (+ the classifier eval on the golden set)."""
    out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "available": metrics is not None,
                           "source_file": metrics_name, "horizons": {}, "classifier_eval": None}
    if metrics:
        ext = metrics.get("extract", {})
        cfg = metrics.get("config", {})
        out.update({"run_date": metrics.get("run_date"), "extract_sha256": (ext.get("sha256") or "")[:12] or None,
                    "extract_max_date": ext.get("max_date"), "test_start": cfg.get("test_start"),
                    "refit_freq": cfg.get("refit_freq"), "cost_bps": cfg.get("cost_bps"),
                    "n_boot": cfg.get("n_boot"), "block_len": cfg.get("block_len"),
                    "n_features": len(cfg.get("features", [])), "features": cfg.get("features", []),
                    "versions": metrics.get("versions", {}), "notes": metrics.get("notes", [])})
        for hk, h in metrics.get("horizons", {}).items():
            exp = h["windows"]["expanding"]
            m = exp["metrics"]
            bh = m.get("buy_and_hold_usd", {})
            vs = _vs_best(exp.get("vs_baselines", {}))
            roll = _vs_best(h["windows"].get("rolling", {}).get("vs_baselines", {}))
            imp = sorted(h.get("importance", []), key=lambda r: -(r.get("gain_share") or 0))[:10]
            out["horizons"][hk] = {
                "horizon": int(hk), "n_test": m.get("n_test"), "test_first": m.get("test_first"),
                "test_last": m.get("test_last"), "share_up_test": _num(m.get("share_up_test")),
                "n_folds": exp.get("folds", {}).get("n_folds"),
                "models": [_model_row(k, v) for k, v in m.get("models", {}).items()],
                "buy_and_hold": {"ann_return": _num(bh.get("ann_return")), "sharpe": _num(bh.get("sharpe")),
                                 "sharpe_ci95": _ci(bh.get("sharpe_ci95"))},
                "vs_best": vs, "rolling_vs_best": roll,
                "sanity_shuffled_auc": {k: _num(v.get("roc_auc"))
                                        for k, v in h.get("sanity_shuffled_target", {}).items()},
                "top_features": [{"feature": r["feature"], "gain_share": _num(r.get("gain_share")),
                                  "perm_logloss_increase": _num(r.get("perm_logloss_increase"), 6)} for r in imp],
                "summary_pt": _summary_pt(int(hk), vs),
            }
    if llm_eval:
        mt = llm_eval.get("metrics", {})
        pick = ("direction_brl_relevant", "direction_brl_all", "topic", "relevance_bin", "horizon")
        out["classifier_eval"] = {
            "model": llm_eval.get("meta", {}).get("model"), "prompt_version": llm_eval.get("meta", {}).get("prompt_version"),
            "n_items": mt.get("n_items"),
            "fields": {k: {"n": mt[k].get("n"), "accuracy": _num(mt[k].get("accuracy"), 4),
                           "f1_macro": _num(mt[k].get("f1_macro"), 4)} for k in pick if k in mt},
            "calibration": [{k: (_num(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                            for r in mt.get("calibration_direction_relevant", []) if isinstance(r, dict)],
            "noise_recall": _num(mt.get("noise_recall"), 4),
            "numbers_grounded_rate": _num(mt.get("numbers_grounded_rate"), 4),
        }
    return out


# ---------------------------------------------------------------- meta and writing

def source_dates(con: duckdb.DuckDBPyConnection) -> dict[str, str | None]:
    """Last data date and last load time per source (what the dashboard shows as 'atualizado em')."""
    q = {
        "ptax_last_date": ("silver.bcb_ptax", "SELECT max(date) FROM silver.bcb_ptax", _day),
        "gold_last_date": ("gold.features_daily", "SELECT max(date) FROM gold.features_daily", _day),
        "bcb_sgs_loaded_at_utc": ("bronze.bcb_sgs", "SELECT max(loaded_at) FROM bronze.bcb_sgs", _iso),
        "focus_loaded_at_utc": ("bronze.bcb_focus", "SELECT max(loaded_at) FROM bronze.bcb_focus", _iso),
        "fred_loaded_at_utc": ("bronze.fred", "SELECT max(loaded_at) FROM bronze.fred", _iso),
        "yahoo_loaded_at_utc": ("bronze.yahoo", "SELECT max(loaded_at) FROM bronze.yahoo", _iso),
        "news_last_published_utc": ("bronze.news", "SELECT max(published_at_utc) FROM bronze.news", _iso),
        "news_loaded_at_utc": ("bronze.news", "SELECT max(loaded_at) FROM bronze.news", _iso),
        "labels_last_utc": ("enrichment.news_labels", "SELECT max(labeled_at_utc) FROM enrichment.news_labels", _iso),
        "predictions_last_utc": ("forecast.daily_predictions",
                                 "SELECT max(created_at_utc) FROM forecast.daily_predictions", _iso),
        "outcomes_last_utc": ("forecast.prediction_outcomes",
                              "SELECT max(resolved_at_utc) FROM forecast.prediction_outcomes", _iso),
    }
    return {k: (fmt(_scalar(con, sql)) if table_exists(con, t) else None) for k, (t, sql, fmt) in q.items()}


def counts(con: duckdb.DuckDBPyConnection) -> dict[str, int | None]:
    tabs = {"news_bronze": "bronze.news", "news_labeled": "enrichment.news_labels",
            "predictions": "forecast.daily_predictions", "outcomes_resolved": "forecast.prediction_outcomes",
            "explanations": "forecast.explanations", "gold_rows": "gold.features_daily"}
    return {k: (int(_scalar(con, f"SELECT count(*) FROM {t}")) if table_exists(con, t) else None)
            for k, t in tabs.items()}


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode("utf-8")


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine="pyarrow", compression="zstd")
    return buf.getvalue()


def _write_if_changed(path: Path, data: bytes) -> bool:
    """Atomic write; skips when the file already has these bytes. Returns True if written."""
    if path.exists() and path.read_bytes() == data:
        return False
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        logger.warning("%s not found; exporting without it", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def export(db: Path = DEFAULT_DB, out: Path = DEFAULT_OUT, metrics_path: Path = DEFAULT_METRICS,
           eval_path: Path = DEFAULT_EVAL, now: datetime | None = None) -> dict:
    """Build every site_data file. Returns meta.json as a dict."""
    out.mkdir(parents=True, exist_ok=True)
    metrics = _read_json(metrics_path)
    feats_list = (metrics or {}).get("config", {}).get("features")
    if not feats_list and (out / "backtest.json").exists():  # runner without metrics: last published features
        feats_list = json.loads((out / "backtest.json").read_text(encoding="utf-8")).get("features")
    feats = frozenset(feats_list or []) or None
    with duckdb_connect(db, read_only=True) as con:
        hist = load_history(con, feats)
        expl = load_explanations(con)
        latest = build_latest(hist, expl, feats)
        hist = hist.drop(columns=["features_json"], errors="ignore")  # internal only, never published
        used = {nid for v in latest["horizons"].values() if v["explanation"]
                for nid in v["explanation"]["news_refs"]}
        ptax = load_ptax(con)
        news = load_news(con, used)
        sources = source_dates(con)
        cnt = counts(con)
    backtest = build_backtest(metrics, _read_json(eval_path), metrics_path.name)
    prev_bt = out / "backtest.json"
    if metrics is None and prev_bt.exists():  # runner without the metrics file: keep the last published summary
        old = json.loads(prev_bt.read_text(encoding="utf-8"))
        if old.get("available"):
            logger.warning("metrics missing; keeping the previous backtest.json (run %s)", old.get("run_date"))
            backtest = old
    sources["backtest_run_date"] = backtest.get("run_date")

    files: dict[str, bytes] = {
        "latest.json": _json_bytes(latest),
        "history.parquet": _parquet_bytes(hist),
        "ptax.parquet": _parquet_bytes(ptax),
        "backtest.json": _json_bytes(backtest),
        "news.parquet": _parquet_bytes(news),
    }
    rows = {"history.parquet": len(hist), "ptax.parquet": len(ptax), "news.parquet": len(news)}
    file_meta = {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "rows": rows.get(n)}
                 for n, b in files.items()}
    content_sha = hashlib.sha256(json.dumps([file_meta, sources, cnt], sort_keys=True).encode()).hexdigest()

    prev = _read_json(out / "meta.json") if (out / "meta.json").exists() else None
    if prev and prev.get("content_sha256") == content_sha:
        exported_at = prev.get("exported_at_utc")
    else:
        exported_at = _iso(now or datetime.now(timezone.utc))
    resolved = hist[hist["resolved"] & hist["is_current"]] if not hist.empty else hist
    meta = {"schema_version": SCHEMA_VERSION, "exported_at_utc": exported_at, "content_sha256": content_sha,
            "files": file_meta, "sources": sources, "counts": cnt | {
                "history_current": int(hist["is_current"].sum()) if not hist.empty else 0,
                "history_resolved_current": len(resolved),
                "history_live_resolved": int((resolved["is_retroactive"] == False).sum()) if len(resolved) else 0,  # noqa: E712
                "news_exported": len(news),
                "news_eligible": int(news["eligible"].sum()) if not news.empty else 0}}
    files["meta.json"] = _json_bytes(meta)

    written = [n for n, b in files.items() if _write_if_changed(out / n, b)]
    logger.info("site_data: %d file(s) written, %d unchanged", len(written), len(files) - len(written))
    return meta | {"_written": written}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export site_data/ for the dashboard.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    ap.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    meta = export(args.db, args.out, args.metrics, args.eval)
    written = meta.pop("_written")
    print(f"site_data em {args.out}: {len(written)} arquivo(s) gravado(s): {', '.join(written) or 'nenhum (sem mudança)'}")
    for n, f in meta["files"].items():
        print(f"  {n:16s} {f['bytes']:>8d} bytes  linhas={f['rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
