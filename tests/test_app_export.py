"""app.export: site_data/ built from a temporary DuckDB (no network, no real database)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from app import export as ex

NOW = datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)
FILES = {"latest.json", "history.parquet", "ptax.parquet", "backtest.json", "news.parquet", "meta.json"}


# ---------------------------------------------------------------- fixtures

def _schemas(con: duckdb.DuckDBPyConnection) -> None:
    for s in ("forecast", "enrichment", "bronze", "silver", "gold"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {s}")


def _forecast_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""CREATE TABLE forecast.daily_predictions (
        as_of_date DATE, horizon INTEGER, model_version VARCHAR, target_date DATE, prob_up DOUBLE, pred_up BOOLEAN,
        pred_label VARCHAR, prob_up_logistic DOUBLE, base_rate_train DOUBLE, baseline_pred_up BOOLEAN,
        ptax_sell DOUBLE, n_train INTEGER, train_last_date DATE, train_data_sha VARCHAR,
        features_json VARCHAR, contributions_json VARCHAR, created_at_utc TIMESTAMP)""")
    con.execute("""CREATE TABLE forecast.prediction_outcomes (
        as_of_date DATE, horizon INTEGER, model_version VARCHAR, target_date DATE, prob_up DOUBLE,
        actual_ret DOUBLE, actual_up BOOLEAN, hit BOOLEAN, baseline_hit BOOLEAN, logistic_hit BOOLEAN,
        brier_model DOUBLE, brier_base_rate DOUBLE, brier_random_walk DOUBLE, resolved_at_utc TIMESTAMP)""")
    con.execute("""CREATE TABLE forecast.explanations (
        as_of_date DATE, horizon INTEGER, prompt_version VARCHAR, prompt_sha VARCHAR, model_version VARCHAR,
        payload_json VARCHAR, headline VARCHAR, explanation VARCHAR, drivers_json VARCHAR, news_refs_json VARCHAR,
        caveat VARCHAR, provider VARCHAR, model VARCHAR, grounded BOOLEAN, fallback_used BOOLEAN,
        attempts_json VARCHAR, created_at_utc TIMESTAMP)""")


def _pred(con, day, h, mv, prob, created, train_sha="SECRET_TRAIN_SHA"):
    con.execute("INSERT INTO forecast.daily_predictions VALUES (?, ?, ?, ?, ?, ?, ?, 0.5, 0.51, true, 5.7, 4000, "
                "?, ?, '[]', '[]', ?)",
                [day, h, mv, pd.Timestamp(day) + pd.offsets.BDay(h), prob, prob > 0.5,
                 "alta do USD" if prob > 0.5 else "queda do USD", pd.Timestamp(day) - pd.offsets.BDay(h),
                 train_sha, created])


def _expl(con, day, h, mv, created, headline, news_refs=("n1",), grounded=True, fallback=False):
    payload = {"fatores": [{"feature": "vix", "rotulo": "Índice de medo (VIX)"}], "api_key": "SHOULD_NOT_LEAK"}
    con.execute("INSERT INTO forecast.explanations VALUES (?, ?, 'explain_v1', 'PROMPT_SHA_X', ?, ?, ?, 'texto', ?, "
                "?, 'aviso', 'gemini', 'g', ?, ?, '[{\"raw\": \"ATTEMPT_SECRET\"}]', ?)",
                [day, h, mv, json.dumps(payload), headline,
                 json.dumps([{"feature": "vix", "valor": "28,3", "efeito": "queda"}]),
                 json.dumps(list(news_refs)), grounded, fallback, created])


def _news_tables(con: duckdb.DuckDBPyConnection, rows: int = 3) -> None:
    con.execute("""CREATE TABLE bronze.news (news_id VARCHAR, source VARCHAR, url VARCHAR, title VARCHAR,
        publisher VARCHAR, domain VARCHAR, published_at_utc TIMESTAMP, published_precision VARCHAR,
        record_raw VARCHAR, loaded_at TIMESTAMP)""")
    con.execute("""CREATE TABLE enrichment.news_labels (news_id VARCHAR, prompt_version VARCHAR, relevance DOUBLE,
        direction_brl VARCHAR, confidence DOUBLE, topic VARCHAR, horizon VARCHAR, rationale VARCHAR,
        provider VARCHAR, model VARCHAR, text_hash VARCHAR, labeled_at_utc TIMESTAMP)""")
    for i in range(1, rows + 1):
        nid = f"n{i}"
        # the same article loaded twice (re-read): the export must keep one row
        for loaded in ("2026-11-26 10:00", "2026-11-27 10:00"):
            con.execute("INSERT INTO bronze.news VALUES (?, 'google_news', ?, ?, 'pub', 'pub.com', ?, 'datetime', "
                        "'RAW_SECRET', ?)", [nid, f"https://pub.com/{i}", f"Título {i}",
                                             f"2026-11-2{i} 12:00", loaded])
        # two labels: the newest one wins
        con.execute("INSERT INTO enrichment.news_labels VALUES (?, 'classify_v1', 0.9, 'neutro', 0.5, 'outro', "
                    "'curto', 'velho', 'gemini', 'g', 'h', '2026-11-26 10:00')", [nid])
        con.execute("INSERT INTO enrichment.news_labels VALUES (?, 'classify_v1', 0.8, 'enfraquece_real', 0.8, "
                    "'fiscal_br', 'curto', 'novo', 'gemini', 'g', 'h', '2026-11-27 10:00')", [nid])


def _ptax(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE TABLE silver.bcb_ptax (date DATE, ptax_sell DOUBLE, ptax_buy DOUBLE, is_dec31_repeat BOOLEAN)")
    days = pd.bdate_range("2022-01-03", "2026-11-26")
    con.executemany("INSERT INTO silver.bcb_ptax VALUES (?, ?, ?, ?)",
                    [[d.date(), 5.0 + i * 1e-4, 5.0 + i * 1e-4 - 0.0005, False] for i, d in enumerate(days)])
    con.execute("INSERT INTO silver.bcb_ptax VALUES ('2025-12-31', 9.9, 9.9, true)")


def _full_db(path: Path) -> Path:
    con = duckdb.connect(str(path))
    _schemas(con)
    _forecast_tables(con)
    # resolved day, then a day re-run with a newer model_version (two versions on 2026-11-26)
    _pred(con, "2026-11-18", 1, "m_old", 0.45, "2026-11-18 23:00")
    _pred(con, "2026-11-26", 1, "m_a", 0.47, "2026-11-27 19:40")
    _pred(con, "2026-11-26", 1, "m_b", 0.49, "2026-11-27 23:49")
    _pred(con, "2026-11-26", 5, "m_c", 0.46, "2026-11-27 23:49")
    con.execute("INSERT INTO forecast.prediction_outcomes VALUES ('2026-11-18', 1, 'm_old', '2026-11-19', 0.45, "
                "0.0134, true, false, true, false, 0.3025, 0.24, 0.25, '2026-11-19 20:00')")
    # explanation of m_b is OLDER than the one of m_a: the export must prefer the same model_version
    _expl(con, "2026-11-26", 1, "m_b", "2026-11-27 23:50", "da m_b", news_refs=("n1",))
    _expl(con, "2026-11-26", 1, "m_a", "2026-11-27 23:59", "da m_a", news_refs=("n2",))
    _news_tables(con)
    _ptax(con)
    con.close()
    return path


def _metrics(path: Path, auc_lo: float = 0.503) -> Path:
    def model(auc):
        return {"accuracy": 0.519, "roc_auc": auc, "brier": 0.2501, "log_loss": 0.69335,
                "ci95": {"accuracy": [0.50, 0.53], "roc_auc": [auc_lo, 0.5405], "log_loss": [0.6909, 0.6957]},
                "strategy": {"3bps": {"ann_return": 0.05, "sharpe": 0.32, "sharpe_ci95": [-0.19, float("nan")]}}}
    vs = {"log_loss": {"random_walk": {"is_best_baseline": True, "baseline_loss": 0.6931, "model_loss": 0.6933,
                                       "mean_diff": -0.0002, "diff_ci95": [-0.0027, 0.0024],
                                       "bootstrap_p_one_sided": 0.56, "dm_stat": -0.16,
                                       "p_value_one_sided": 0.563}}}
    m = {"run_date": "2026-11-27", "extract": {"sha256": "abcdef0123456789", "max_date": "2026-11-26"},
         "config": {"features": ["a", "b"], "refit_freq": "QS", "block_len": 20, "n_boot": 1000,
                    "test_start": "2012-01-01", "cost_bps": 3.0},
         "horizons": {"1": {"windows": {"expanding": {
             "metrics": {"n_test": 3731, "test_first": "2012-01-02", "test_last": "2026-11-25",
                         "models": {"random_walk": model(0.5), "lightgbm": model(0.521)},
                         "buy_and_hold_usd": {"ann_return": 0.076, "sharpe": 0.54}},
             "folds": {"n_folds": 60}, "vs_baselines": vs}}, "importance": [],
             "sanity_shuffled_target": {"lightgbm": {"roc_auc": 0.486}}}}}
    # allow_nan=True on purpose: metrics_latest.json may contain NaN; the export must emit strict JSON
    path.write_text(json.dumps(m, allow_nan=True), encoding="utf-8")
    return path


@pytest.fixture()
def full_db(tmp_path: Path) -> Path:
    return _full_db(tmp_path / "radar.duckdb")


def _run(db: Path, out: Path, metrics: Path | None = None, now: datetime = NOW) -> dict:
    return ex.export(db, out, metrics or out.parent / "no_metrics.json", out.parent / "no_eval.json", now=now)


def _strict_json(path: Path) -> dict:
    def bad(c):
        raise ValueError(f"non-strict JSON constant {c} in {path.name}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=bad)


# ---------------------------------------------------------------- tests

def test_empty_database_writes_every_file(tmp_path: Path) -> None:
    db = tmp_path / "empty.duckdb"
    duckdb.connect(str(db)).close()
    meta = _run(db, tmp_path / "out")
    assert set(meta["_written"]) == FILES
    latest = _strict_json(tmp_path / "out" / "latest.json")
    assert latest["horizons"] == {} and latest["as_of_date"] is None
    assert _strict_json(tmp_path / "out" / "backtest.json")["available"] is False
    assert all(v is None for v in meta["sources"].values())


def test_tables_exist_but_are_empty(tmp_path: Path) -> None:
    db = tmp_path / "e.duckdb"
    con = duckdb.connect(str(db))
    _schemas(con)
    _forecast_tables(con)
    _news_tables(con, rows=0)
    con.execute("CREATE TABLE silver.bcb_ptax (date DATE, ptax_sell DOUBLE, ptax_buy DOUBLE, is_dec31_repeat BOOLEAN)")
    con.close()
    meta = _run(db, tmp_path / "out")
    assert meta["files"]["history.parquet"]["rows"] == 0
    assert meta["files"]["ptax.parquet"]["rows"] == 0
    assert meta["files"]["news.parquet"]["rows"] == 0


def test_missing_db_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _run(tmp_path / "nope.duckdb", tmp_path / "out")


def test_current_row_and_explanation_choice(full_db: Path, tmp_path: Path) -> None:
    _run(full_db, tmp_path / "out")
    latest = _strict_json(tmp_path / "out" / "latest.json")
    h1 = latest["horizons"]["1"]
    assert h1["model_version"] == "m_b"                       # last written on the newest day
    assert h1["explanation"]["headline"] == "da m_b"          # same model_version beats a newer explanation
    assert h1["explanation"]["drivers"][0]["label"] == "Índice de medo (VIX)"
    assert latest["horizons"]["5"]["explanation"] is None     # no explanation for h=5
    assert latest["as_of_date"] == "2026-11-26"
    assert latest["generated_at_utc"] == "2026-11-27T23:50:00Z"  # data-derived, not the clock

    hist = pd.read_parquet(tmp_path / "out" / "history.parquet")
    cur = hist[hist["is_current"]]
    assert len(hist) == 4 and len(cur) == 3
    assert set(cur["model_version"]) == {"m_old", "m_b", "m_c"}
    assert cur.groupby(["as_of_date", "horizon"]).size().max() == 1
    old = hist[hist["model_version"] == "m_old"].iloc[0]
    assert bool(old["resolved"]) and not bool(old["hit"])


def test_news_dedup_newest_label_and_used_flag(full_db: Path, tmp_path: Path) -> None:
    _run(full_db, tmp_path / "out")
    news = pd.read_parquet(tmp_path / "out" / "news.parquet")
    assert news["news_id"].is_unique and len(news) == 3
    assert set(news["rationale"]) == {"novo"}
    assert news["eligible"].all()
    assert news.set_index("news_id")["used_in_explanation"].to_dict() == {"n1": True, "n2": False, "n3": False}


def test_ptax_window_and_dec31_repeat_removed(full_db: Path, tmp_path: Path) -> None:
    _run(full_db, tmp_path / "out")
    ptax = pd.read_parquet(tmp_path / "out" / "ptax.parquet")
    assert ptax["ptax_sell"].max() < 9  # is_dec31_repeat row dropped
    assert str(ptax["date"].min()) >= "2023-11-26" and str(ptax["date"].max()) == "2026-11-26"


def test_idempotent_second_run_writes_nothing(full_db: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    metrics = _metrics(tmp_path / "metrics_latest.json")
    first = _run(full_db, out, metrics)
    before = {n: (out / n).read_bytes() for n in FILES}
    second = _run(full_db, out, metrics, now=datetime(2027, 1, 1, tzinfo=timezone.utc))
    assert second["_written"] == []
    assert {n: (out / n).read_bytes() for n in FILES} == before
    assert second["exported_at_utc"] == first["exported_at_utc"] == "2026-11-27T22:00:00Z"
    assert not list(out.glob("*.tmp"))


def test_new_data_changes_hash_and_export_time(full_db: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = _run(full_db, out)
    con = duckdb.connect(str(full_db))
    _pred(con, "2026-11-27", 1, "m_d", 0.55, "2026-11-28 23:00")
    con.close()
    second = _run(full_db, out, now=datetime(2026, 11, 28, 23, 30, tzinfo=timezone.utc))
    assert second["content_sha256"] != first["content_sha256"]
    assert second["exported_at_utc"] == "2026-11-28T23:30:00Z"
    assert {"latest.json", "history.parquet", "meta.json"} <= set(second["_written"])


def test_backtest_summary_and_strict_json(full_db: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run(full_db, out, _metrics(tmp_path / "metrics_latest.json"))
    bt = _strict_json(out / "backtest.json")  # NaN in the source became null
    h = bt["horizons"]["1"]
    lgbm = next(m for m in h["models"] if m["model"] == "lightgbm")
    assert lgbm["sharpe_3bps_ci95"] == [-0.19, None]
    assert lgbm["roc_auc_ci95"] == [0.503, 0.5405]
    assert h["vs_best"]["log_loss"]["verdict"] == "empate"
    assert "empata" in h["summary_pt"]
    assert bt["extract_sha256"] == "abcdef012345" and bt["n_features"] == 2
    for name in ("latest.json", "meta.json"):
        _strict_json(out / name)


def test_missing_metrics_keeps_previous_backtest(full_db: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    _run(full_db, out, _metrics(tmp_path / "metrics_latest.json"))
    meta = _run(full_db, out)  # runner without metrics_latest.json
    assert "backtest.json" not in meta["_written"]
    assert _strict_json(out / "backtest.json")["available"] is True


def test_no_secret_or_internal_column_exported(full_db: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFAKEKEY_for_test_123")
    monkeypatch.setenv("FRED_API_KEY", "fredfakekey0123456789")
    out = tmp_path / "out"
    _run(full_db, out, _metrics(tmp_path / "metrics_latest.json"))
    blob = b"".join((out / n).read_bytes() for n in FILES)
    for needle in (b"AIzaFAKEKEY", b"fredfakekey", b"SHOULD_NOT_LEAK", b"ATTEMPT_SECRET", b"PROMPT_SHA_X",
                   b"SECRET_TRAIN_SHA", b"RAW_SECRET", b"payload_json", b"attempts_json"):
        assert needle not in blob, needle
    hist = pd.read_parquet(out / "history.parquet")
    assert not {"features_json", "contributions_json", "train_data_sha"} & set(hist.columns)


def test_export_does_not_load_dotenv() -> None:
    src = Path(ex.__file__).read_text(encoding="utf-8")
    assert "dotenv" not in src and ".env" not in src.replace("site_data", "")


def test_iso_and_num_helpers() -> None:
    assert ex._iso(pd.Timestamp("2026-11-27 23:58:19.9")) == "2026-11-27T23:58:19Z"
    assert ex._iso(pd.Timestamp("2026-11-27 20:58", tz="America/Sao_Paulo")) == "2026-11-27T23:58:00Z"
    assert ex._iso(None) is None and ex._iso(pd.NaT) is None
    assert ex._num(float("nan")) is None and ex._num(float("inf")) is None and ex._num("x") is None
    assert ex._ci([1, 2, 3]) is None


# ---------------------------------------------------------------- live vs retroactive (re-review of Phase 10)

def _retro_flags(tmp_path: Path, rows: list[tuple[str, int, str]]) -> dict[tuple[str, int], bool]:
    """is_retroactive per (as_of_date, horizon) for predictions created at the given UTC instants."""
    db = tmp_path / "retro.duckdb"
    con = duckdb.connect(str(db))
    _schemas(con)
    _forecast_tables(con)
    for i, (day, h, created) in enumerate(rows):
        _pred(con, day, h, f"m{i}", 0.45, created)
    hist = ex.load_history(con)
    con.close()
    return {(str(r.as_of_date), int(r.horizon)): bool(r.is_retroactive) for r in hist.itertuples()}


def test_retroactive_backfill_and_same_day_live(tmp_path: Path) -> None:
    flags = _retro_flags(tmp_path, [
        ("2026-11-18", 1, "2026-11-27 19:41"),   # backfilled 7 business days later
        ("2026-11-26", 5, "2026-11-26 22:20"),   # daily cron 19:20 BRT on the data day
    ])
    assert flags[("2026-11-18", 1)] is True
    assert flags[("2026-11-26", 5)] is False


def test_h1_created_after_target_ptax_is_not_live(tmp_path: Path) -> None:
    # as_of 26/11, target 27/11; created 27/11 21:57 BRT (2026-11-28 00:57 UTC), when PTAX 27/11 was already out
    flags = _retro_flags(tmp_path, [("2026-11-26", 1, "2026-11-28 00:57")])
    assert flags[("2026-11-26", 1)] is True


def test_h5_deadline_is_next_business_day_13h(tmp_path: Path) -> None:
    # as_of Fri 27/11 -> deadline Mon 30/11 13:00 BRT (16:00 UTC) for both horizons
    flags = _retro_flags(tmp_path, [("2026-11-27", 5, "2026-11-30 15:59"), ("2026-11-27", 1, "2026-11-30 16:00")])
    assert flags[("2026-11-27", 5)] is False
    assert flags[("2026-11-27", 1)] is True


# ---------------------------------------------------------------- Phase 10.1: optional driver weight

def test_driver_weight_is_optional(tmp_path: Path) -> None:
    """`weight` comes from payload.fatores[].peso_no_modelo; old payloads without it export null (schema v1)."""
    drivers = json.dumps([{"feature": "vix", "valor": "28", "efeito": "queda"}])
    old = pd.Series({"payload_json": json.dumps({"fatores": [{"feature": "vix", "rotulo": "VIX"}]}),
                     "drivers_json": drivers})
    new = pd.Series({"payload_json": json.dumps({"fatores": [{"feature": "vix", "rotulo": "VIX",
                                                              "peso_no_modelo": "17%"}]}),
                     "drivers_json": drivers})
    assert ex._drivers(old)[0]["weight"] is None
    assert ex._drivers(new)[0] == {"feature": "vix", "label": "VIX", "valor": "28", "efeito": "queda",
                                   "weight": "17%"}
    out = tmp_path / "out"
    _run(_full_db(tmp_path / "w.duckdb"), out)
    drv = _strict_json(out / "latest.json")["horizons"]["1"]["explanation"]["drivers"]
    assert drv and all("weight" in d and d["weight"] is None for d in drv)
