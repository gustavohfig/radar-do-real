"""Re-review of the Phase 4 fix (no network): Google per-query isolation, bad URL skipped,
bronze written before parse; run_all GDELT budget and exit codes."""

from __future__ import annotations

import json
from datetime import date

import duckdb
import pytest

from ingestion import bronze_upsert, news_gdelt, news_google_rss as g, run_all
from ingestion.common import HttpResponse
from ingestion.news_common import QueryFailures, ensure_tables
from tests.test_news_google_rss import LINK_A, LINK_B, feed, item


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(g, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    bodies: dict[str, str] = {}
    calls: list[dict] = []

    def fake_get(session, url, params, **kw):
        calls.append(params)
        for qid, text in bodies.items():
            if params["q"].startswith(g.QUERIES[qid].text):
                return HttpResponse(200, url, "application/xml", text)
        return HttpResponse(200, url, "application/xml", feed(item(LINK_A)))

    monkeypatch.setattr(g, "get_with_retry", fake_get)
    yield con, bodies, calls, tmp_path
    con.close()


def n(con, table):
    return con.execute(f"select count(*) from {table}").fetchall()[0][0]


# ---- Google ---------------------------------------------------------------------------------

def test_google_failing_query_is_isolated(env):
    con, bodies, calls, tmp_path = env
    bodies["pt_bc_copom"] = "<html>Our systems have detected unusual traffic</html>"
    with pytest.raises(QueryFailures) as exc:
        g.run(con, ["pt_cambio", "pt_bc_copom", "en_dollar"], start=date(2026, 11, 20), end=date(2026, 11, 21))
    assert set(exc.value.failures) == {"pt_bc_copom"}
    logged = con.execute("select query_id, count(*) from bronze.news_fetch_log group by 1 order by 1").fetchall()
    assert logged == [("en_dollar", 2), ("pt_cambio", 2)]           # the query after the failure still ran
    assert sum(c["q"].startswith(g.QUERIES["pt_bc_copom"].text) for c in calls) == 1  # stopped at its 1st day


def test_google_bronze_written_before_parse_error(env):
    con, bodies, _, tmp_path = env
    bodies["pt_cambio"] = "<html>consent.google.com</html>"
    with pytest.raises(QueryFailures):
        g.run(con, ["pt_cambio"], start=date(2026, 11, 20), end=date(2026, 11, 20))
    [f] = list((tmp_path / "data" / "bronze" / "news_google_rss").rglob("*.json"))
    meta = json.loads(f.read_text(encoding="utf-8"))
    assert meta["metadata"]["record_count"] is None and meta["metadata"]["truncated"] is False
    assert "unexpected" in meta["metadata"]["parse_error"]
    assert meta["response"]["body"].startswith("<html>")
    assert n(con, "bronze.news_fetch_log") == 0  # not logged: the day is re-requested next run


def test_google_bad_url_item_is_skipped(env):
    con, bodies, _, _ = env
    bodies["pt_cambio"] = feed(item(LINK_A), item("http://news.google.com:abc/x"), item("relative/path"), item(LINK_B))
    [s] = g.run(con, ["pt_cambio"], start=date(2026, 11, 20), end=date(2026, 11, 20))
    assert s.items == 4 and s.news.inserted == 2
    assert con.execute("select item_count from bronze.news_fetch_log").fetchall() == [(4,)]


def test_google_cli_exit_1_on_query_failure(env, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(g, "run", lambda *a, **k: (_ for _ in ()).throw(QueryFailures({"pt_cambio": "x"})))
    assert g.main(["--db", str(tmp_path / "t.duckdb")]) == 1
    assert "FAILED" in capsys.readouterr().out


# ---- run_all + GDELT budget ---------------------------------------------------------------------

def _gdelt(monkeypatch, tl_exc=None, art_exc=None):
    seen: dict[str, object] = {}

    def tl(con):
        seen["tl"] = news_gdelt._resolve_deadline(None, None)
        if tl_exc:
            raise tl_exc

    def art(con):
        seen["art"] = news_gdelt._resolve_deadline(None, None)
        if art_exc:
            raise art_exc

    monkeypatch.setattr(news_gdelt, "run_timelines", tl)
    monkeypatch.setattr(news_gdelt, "run", art)
    return seen


def test_run_gdelt_only_throttling_is_ok(monkeypatch, caplog):
    _gdelt(monkeypatch,
           tl_exc=QueryFailures({"gd_en_fed/timelinevolraw": "Throttled"}, {"gd_en_fed/timelinevolraw"}),
           art_exc=QueryFailures({"gd_br_mercado": "Throttled"}, {"gd_br_mercado"}))
    assert run_all.run_gdelt(None) is None
    assert "throttled" in caplog.text


def test_run_gdelt_real_error_raises(monkeypatch):
    _gdelt(monkeypatch, art_exc=QueryFailures({"gd_br_mercado": "GdeltQueryError: x", "gd_en_brazil": "T"},
                                              {"gd_en_brazil"}))
    with pytest.raises(RuntimeError, match="gd_br_mercado") as exc:
        run_all.run_gdelt(None)
    assert "gd_en_brazil" not in str(exc.value)


def test_run_gdelt_any_exception_is_isolated(monkeypatch):
    calls = []

    def tl(con):
        calls.append("tl")
        raise duckdb.IOException("disk")

    monkeypatch.setattr(news_gdelt, "run_timelines", tl)
    monkeypatch.setattr(news_gdelt, "run", lambda con: calls.append("art"))
    with pytest.raises(RuntimeError, match="timelines: IOException"):
        run_all.run_gdelt(None)
    assert calls == ["tl", "art"]


def test_run_gdelt_shares_one_budget_from_cli(monkeypatch, tmp_path):
    seen = _gdelt(monkeypatch)
    monkeypatch.setattr(run_all, "SOURCES", {"news_gdelt": run_all.run_gdelt})
    assert run_all.main(["--db", str(tmp_path / "t.duckdb"), "--gdelt-max-minutes", "3"]) == 0
    assert seen["tl"] is seen["art"]
    assert 0 < seen["tl"].remaining() <= 180
    assert news_gdelt._resolve_deadline(None, None).remaining() == float("inf")  # budget reset after


def test_run_all_gdelt_max_minutes_zero_is_unlimited(monkeypatch, tmp_path):
    seen = _gdelt(monkeypatch)
    monkeypatch.setattr(run_all, "SOURCES", {"news_gdelt": run_all.run_gdelt})
    assert run_all.main(["--db", str(tmp_path / "t.duckdb"), "--gdelt-max-minutes", "0"]) == 0
    assert seen["tl"].remaining() == float("inf")


def test_run_all_exit_codes_with_gdelt(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(run_all, "SOURCES", {"news_gdelt": run_all.run_gdelt})
    _gdelt(monkeypatch, tl_exc=QueryFailures({"a/timelinetone": "T"}, {"a/timelinetone"}))
    assert run_all.main(["--db", str(tmp_path / "a.duckdb")]) == 0
    _gdelt(monkeypatch, tl_exc=QueryFailures({"a/timelinetone": "GdeltQueryError"}))
    assert run_all.main(["--db", str(tmp_path / "b.duckdb")]) == 1
    assert "failed=['news_gdelt']" in capsys.readouterr().out


def test_run_all_default_gdelt_budget_is_20():
    assert news_gdelt.DEFAULT_MAX_MINUTES == 20
