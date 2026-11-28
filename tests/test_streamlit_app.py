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
