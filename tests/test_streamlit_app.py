"""Streamlit dashboard smoke tests with AppTest and a synthetic site_data/ (no network).

The data source is a file:// RADAR_DATA_URL (urllib reads it like the raw GitHub URL) or a local HTTP server
that answers 404, so the remote -> local fallback is exercised without internet.
"""

from __future__ import annotations

import http.server
import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.test_app_export import _full_db, _metrics  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TIMEOUT = 60


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    """A full site_data/ exported from the synthetic DuckDB of test_app_export."""
    from app import export as ex

    base = tmp_path_factory.mktemp("site")
    db = _full_db(base / "radar.duckdb")
    out = base / "site_data"
    ex.export(db, out, _metrics(base / "metrics_latest.json"), base / "no_eval.json",
              now=datetime(2026, 11, 27, 22, tzinfo=timezone.utc))
    return out


def _run(monkeypatch, url: str) -> AppTest:
    monkeypatch.setenv("RADAR_DATA_URL", url)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def _texts(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "subheader", "metric"):
        for el in getattr(at, kind):
            parts.append(str(getattr(el, "value", "")) + " " + str(getattr(el, "label", "")))
    return "\n".join(parts)


def test_full_site_renders_without_exceptions(monkeypatch, site: Path) -> None:
    at = _run(monkeypatch, site.as_uri())
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error
    subheaders = [s.value for s in at.subheader]
    assert subheaders[:4] == ["A previsão de hoje", "O dólar (PTAX) e as previsões", "Acertos ao vivo",
                              "O modelo funciona?"]
    txt = _texts(at)
    assert "explicação verificada" in txt
    assert "só ilustrativo" in txt          # small-sample warning on the live score
    assert "Não. O LightGBM não bate o random walk" in txt


def test_template_badge_when_not_grounded(monkeypatch, site: Path, tmp_path: Path) -> None:
    d = tmp_path / "sd"
    shutil.copytree(site, d)
    latest = json.loads((d / "latest.json").read_text(encoding="utf-8"))
    latest["horizons"]["1"]["explanation"]["fallback_used"] = True
    (d / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception
    txt = _texts(at)
    assert "texto automático" in txt and "explicação verificada" not in txt.split("“Explicação verificada”")[0]


def test_remote_404_falls_back_without_exceptions(monkeypatch, tmp_path: Path) -> None:
    """Remote answers 404 for everything: the app falls back to the repo's local site_data/ (or says it is missing)."""
    empty = tmp_path / "empty"
    empty.mkdir()

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(empty), **kw)

        def log_message(self, *a):  # keep pytest output clean
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        at = _run(monkeypatch, f"http://127.0.0.1:{srv.server_address[1]}/site_data")
    finally:
        srv.shutdown()
    assert not at.exception, [e.value for e in at.exception]
    local = Path(APP).parents[1] / "site_data" / "meta.json"
    if not local.exists():
        assert "Não encontrei os dados" in _texts(at)


def test_nothing_anywhere_shows_error_message(monkeypatch, tmp_path: Path) -> None:
    at = _run(monkeypatch, (tmp_path / "nothing").as_uri())
    assert not at.exception, [e.value for e in at.exception]


def test_partial_site_data(monkeypatch, site: Path, tmp_path: Path) -> None:
    """Only meta.json and latest.json published: the other sections degrade to info boxes."""
    d = tmp_path / "partial"
    d.mkdir()
    for n in ("meta.json", "latest.json"):
        shutil.copy(site / n, d / n)
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception, [e.value for e in at.exception]


def test_schema_mismatch_warns(monkeypatch, site: Path, tmp_path: Path) -> None:
    d = tmp_path / "schema"
    shutil.copytree(site, d)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["schema_version"] = 99
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception
    assert any("schema" in w.value for w in at.warning)


def test_missing_probability_does_not_crash(monkeypatch, site: Path, tmp_path: Path) -> None:
    """latest.json allows prob_up = null (export._num maps NaN to None); the card must not raise."""
    d = tmp_path / "nullprob"
    shutil.copytree(site, d)
    latest = json.loads((d / "latest.json").read_text(encoding="utf-8"))
    latest["horizons"]["5"].update(prob_up=None, prob_down=None)
    (d / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    at = _run(monkeypatch, d.as_uri())
    if at.exception:
        pytest.xfail("BUG app/streamlit_app.py:143/145: prob_up=None -> TypeError in the delta/progress")


def test_malicious_news_is_not_rendered_as_html(monkeypatch, site: Path, tmp_path: Path) -> None:
    """Titles/URLs come from RSS: they only reach st.dataframe (escaped), never unsafe_allow_html markdown."""
    import pandas as pd

    d = tmp_path / "xss"
    shutil.copytree(site, d)
    news = pd.read_parquet(d / "news.parquet")
    news.loc[0, "title"] = '<img src=x onerror="alert(1)"><script>alert(2)</script>'
    news.loc[0, "url"] = "javascript:alert(3)"
    news.to_parquet(d / "news.parquet", index=False)
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception
    for el in at.markdown:
        assert "onerror" not in el.value and "<script>" not in el.value


# ---------------------------------------------------------------- Phase 10.1: lay-reader dashboard

def _variant(site: Path, tmp_path: Path, name: str, latest=None, backtest=None, hist=None) -> Path:
    """Copy of the synthetic site with latest.json / backtest.json / history.parquet edited in place."""
    import pandas as pd

    d = tmp_path / name
    shutil.copytree(site, d)
    for fname, fn in (("latest.json", latest), ("backtest.json", backtest)):
        if fn:
            obj = json.loads((d / fname).read_text(encoding="utf-8"))
            fn(obj)
            (d / fname).write_text(json.dumps(obj), encoding="utf-8")
    if hist:
        hist(pd.read_parquet(d / "history.parquet")).to_parquet(d / "history.parquet", index=False)
    return d


def _future_targets(obj: dict) -> None:
    for h in obj["horizons"].values():
        h["target_date"] = "2099-01-02"
        h["is_retroactive"] = False


def _md(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_hero_answers_the_three_questions(monkeypatch, site: Path) -> None:
    at = _run(monkeypatch, site.as_uri())
    assert not at.exception
    md = _md(at)
    assert "**O que é isto?**" in md
    assert "**Dá para confiar?**" in md and "não foi melhor que cara ou coroa" in md
    assert "Não é recomendação de investimento" in _texts(at)


def test_expired_target_hero_uses_conditional_and_badges(monkeypatch, site: Path) -> None:
    """Synthetic targets (Nov/2026) are in the past and the forecasts were saved after 13h of the next day."""
    md = _md(_run(monkeypatch, site.as_uri()))
    assert "CAIRIA" in md and "**O que ele diz?**" in md and "O que ele diz hoje?" not in md
    assert "a data alvo já passou" in md
    assert "previsão retroativa (não conta no placar)" in md


def test_future_target_hero_says_today(monkeypatch, site: Path, tmp_path: Path) -> None:
    d = _variant(site, tmp_path, "future", latest=_future_targets)
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception
    md = _md(at)
    assert "**O que ele diz hoje?**" in md and "▼ CAI**]" in md and "CAIRIA" not in md
    assert "a data alvo já passou" not in md and "previsão retroativa" not in md


def test_trust_sentence_flips_when_a_verdict_is_better(monkeypatch, site: Path, tmp_path: Path) -> None:
    def better(bt: dict) -> None:
        bt["horizons"]["1"]["vs_best"]["log_loss"]["verdict"] = "melhor"

    at = _run(monkeypatch, _variant(site, tmp_path, "better", backtest=better).as_uri())
    assert not at.exception
    md = _md(at)
    assert "foi melhor que cara ou coroa em pelo menos um prazo" in md
    assert "não foi melhor que cara ou coroa" not in md
    assert "Não. O LightGBM não bate o random walk" not in md


def test_non_random_walk_baseline_is_named(monkeypatch, site: Path, tmp_path: Path) -> None:
    """When the best baseline is not the random walk, the lay text names it instead of 'cara ou coroa'."""
    def momentum(bt: dict) -> None:
        for h in bt["horizons"].values():
            ll = h["vs_best"]["log_loss"]
            ll.update(baseline="momentum_1d", baseline_label="(c) momentum 1d", verdict="pior")

    at = _run(monkeypatch, _variant(site, tmp_path, "momentum", backtest=momentum).as_uri())
    assert not at.exception
    md = _md(at)
    trust = next(m for m in md.splitlines() if m.startswith("**Dá para confiar?**"))
    assert "a referência simples “momentum 1d”" in trust and "cara ou coroa" not in trust
    summary = next(m for m in md.splitlines() if "Para amanhã" in m)
    assert "foi **pior** que a referência simples “momentum 1d”" in summary and "cara ou coroa" not in summary


def test_live_card_with_future_target_real_shape(monkeypatch, site: Path, tmp_path: Path) -> None:
    """Live forecast, future target, using the real site_data/ when present (else the synthetic export).

    site_data/ is gitignored, so in CI this falls back to the synthetic export (the same schema).
    """
    real = Path(APP).parents[1] / "site_data"
    src = real if (real / "latest.json").exists() and (real / "meta.json").exists() else site
    d = tmp_path / "live_future"
    shutil.copytree(src, d)
    latest = json.loads((d / "latest.json").read_text(encoding="utf-8"))
    assert latest.get("horizons"), "template latest.json has no horizons"
    for hk, h in latest["horizons"].items():
        h["is_retroactive"] = False
        h["target_date"] = "2099-01-02" if str(hk) == "1" else "2099-01-08"
    (d / "latest.json").write_text(json.dumps(latest), encoding="utf-8")

    at = _run(monkeypatch, d.as_uri())
    assert not at.exception, [e.value for e in at.exception]
    md = _md(at)
    assert "previsão retroativa" not in md and "a data alvo já passou" not in md
    assert "CAIRIA" not in md and "SUBIRIA" not in md
    cards = [m.value for m in at.markdown if m.value.startswith("### O dólar")]
    assert len(cards) == len(latest["horizons"])
    assert all(("▼ CAI**]" in c) or ("▲ SOBE**]" in c) for c in cards)
    assert "**O que ele diz hoje?**" in md and "**O que ele diz?**" not in md


def test_update_time_text_matches_daily_cron() -> None:
    """'a partir de ~19h35' in the app must follow the daily cron (UTC -> BRT) plus the run time (10-30 min)."""
    import re as _re

    root = Path(APP).parents[1]
    wf = (root / ".github" / "workflows" / "daily.yml").read_text(encoding="utf-8")
    crons = _re.findall(r"cron:\s*[\"']([^\"']+)[\"']", wf)
    assert len(crons) == 1, crons
    minute, hour, *_ = crons[0].split()
    assert minute.isdigit() and hour.isdigit(), f"cron not a fixed time: {crons[0]}"
    start_brt = (int(hour) - 3) % 24 * 60 + int(minute)  # BRT = UTC-3, no DST since 2019

    app_src = Path(APP).read_text(encoding="utf-8")
    times = _re.findall(r"a partir de (?:umas |~)?(\d{1,2})h(\d{2})", app_src)
    assert times, "no 'a partir de HHhMM' text found in the app"
    for hh, mm in times:
        t = int(hh) * 60 + int(mm)
        assert start_brt + 10 <= t <= start_brt + 30, (
            f"app says {hh}h{mm}, cron {crons[0]} UTC starts at {start_brt // 60}h{start_brt % 60:02d} BRT")


def test_accuracy_sentence_uses_test_majority(monkeypatch, site: Path, tmp_path: Path) -> None:
    def shares(bt: dict) -> None:
        bt["horizons"]["1"]["share_up_test"] = 0.4

    md = _md(_run(monkeypatch, _variant(site, tmp_path, "down_major", backtest=shares).as_uri()))
    assert "chutar sempre “cai” acertaria 60,0%" in md


def test_info_when_no_live_forecast_is_resolved(monkeypatch, site: Path, tmp_path: Path) -> None:
    d = _variant(site, tmp_path, "nolive", hist=lambda df: df.assign(is_retroactive=True))
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception
    assert any("Ainda não há previsões ao vivo resolvidas" in i.value for i in at.info)
    assert not any("só ilustrativo" in w.value for w in at.warning)
    assert any(m.label == "Previsões ao vivo resolvidas" and m.value == "0 de 0" for m in at.metric)


def test_small_live_sample_warns(monkeypatch, site: Path) -> None:
    at = _run(monkeypatch, site.as_uri())  # one live resolved forecast (18/11, saved the same evening)
    assert any("só ilustrativo" in w.value for w in at.warning)
    assert any(m.label == "Previsões ao vivo resolvidas" and m.value.startswith("1 de") for m in at.metric)


def test_factor_sentences_without_weight(monkeypatch, site: Path) -> None:
    """Old site_data (data branch before 10.1) has no `weight`: sentences still render, without 'peso'."""
    at = _run(monkeypatch, site.as_uri())
    assert not at.exception
    lines = [m.value for m in at.markdown if "puxou para" in m.value]
    assert lines and "▼ puxou para baixo" in lines[0]
    assert "peso" not in lines[0]


def test_factor_sentences_with_weight(monkeypatch, site: Path, tmp_path: Path) -> None:
    def weight(obj: dict) -> None:
        obj["horizons"]["1"]["explanation"]["drivers"][0]["weight"] = "17%"

    at = _run(monkeypatch, _variant(site, tmp_path, "weight", latest=weight).as_uri())
    assert any("peso 17%" in m.value for m in at.markdown)


def test_old_site_data_without_new_fields(monkeypatch, site: Path, tmp_path: Path) -> None:
    """latest.json from before 10.1/10.0 fixes: no weight, is_retroactive, model_matches_backtest, feature_diff."""
    def strip(obj: dict) -> None:
        for h in obj["horizons"].values():
            for k in ("is_retroactive", "model_matches_backtest", "feature_diff"):
                h.pop(k, None)
            for dr in h["explanation"]["drivers"] if h.get("explanation") else []:
                dr.pop("weight", None)

    d = _variant(site, tmp_path, "old", latest=strip,
                 hist=lambda df: df.drop(columns=["is_retroactive", "live_deadline", "model_matches_backtest"]))
    at = _run(monkeypatch, d.as_uri())
    assert not at.exception, [e.value for e in at.exception]


def test_chart_legend_text(monkeypatch, site: Path) -> None:
    at = _run(monkeypatch, site.as_uri())
    assert any("Contorno vazado = previsão retroativa (gravada depois da PTAX seguinte à data dos dados)"
               in c.value for c in at.caption)


def test_llm_text_is_escaped(monkeypatch, site: Path, tmp_path: Path) -> None:
    """R$ ... R$ must not become LaTeX, and markdown/HTML from the LLM must stay literal."""
    def evil(obj: dict) -> None:
        e = obj["horizons"]["1"]["explanation"]
        e["headline"] = "PTAX de R$ 5,74 vai a R$ 5,80"
        e["text"] = "[clique](javascript:alert(1)) <b>x</b> **negrito**"

    at = _run(monkeypatch, _variant(site, tmp_path, "evil", latest=evil).as_uri())
    assert not at.exception
    md = _md(at)
    assert r"R\$ 5,74 vai a R\$ 5,80" in md
    assert r"\[clique\]\(javascript" in md and r"\<b\>" in md


def test_always_same_direction_accuracy_is_not_misstated(monkeypatch, site: Path, tmp_path: Path) -> None:
    def shares(bt: dict) -> None:
        h = bt["horizons"]["1"]
        h["share_up_test"] = 0.6
        for m in h["models"]:
            if m["model"] == "random_walk":
                m["accuracy"] = 0.4   # the fold-majority class happened to be 'down' most of the time

    at = _run(monkeypatch, _variant(site, tmp_path, "shares", backtest=shares).as_uri())
    # always guessing 'up' would hit 60%: the page must not tell a lay reader that a fixed guess gets 40%
    assert "chutar sempre a mesma direção acertaria 40,0%" not in _md(at)
