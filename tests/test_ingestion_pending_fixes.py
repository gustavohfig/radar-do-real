"""Pending-item fixes of ingestion/ (Phase 4.1 follow-ups): typed RetriesExhausted, GDELT budget split,
re-read of truncated windows (fetch_gaps / _ingest_covering), QueryFailures.results, run_all budget scope.
No network: fake HTTP and a fake clock. Adapted by the reviewer from the de's ad-hoc checks."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta

import duckdb
import pytest

from ingestion import bronze_upsert, news_gdelt as g, news_google_rss as gg, run_all
from ingestion.common import HttpResponse, RetriesExhausted, RetryPolicy, get_with_retry
from ingestion.news_common import Deadline, QueryFailures, ensure_tables
from tests.test_news_gdelt import art, body
from tests.test_news_gdelt_budget import FakeClock


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(g, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(g, "MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    calls = []
    state = {"answer": lambda p: "{}"}

    def fake(session, url, params, **kw):
        calls.append(dict(params))
        return HttpResponse(200, url, "application/json", state["answer"](params))

    monkeypatch.setattr(g, "get_with_retry", fake)
    yield con, state, calls
    con.close()


def _full(end: datetime, n: int = g.MAX_RECORDS, step: int = 1):
    return [art(f"https://x.com/{end:%Y%m%d%H%M}/{i}", seen=(end - timedelta(minutes=step * i)).strftime("%Y%m%dT%H%M%SZ"))
            for i in range(n)]


def test_incremental_truncated_window_is_reread(env, monkeypatch):
    con, state, calls = env
    w0, w1 = datetime(2026, 11, 20), datetime(2026, 11, 21)
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [(w0, w1)])

    def answer(p):
        end = datetime.strptime(p["enddatetime"], "%Y%m%d%H%M%S")
        return body(*_full(end)) if end == w1 else body(art("https://x.com/old", seen="20261120T010000Z"))

    state["answer"] = answer
    out = g.run(con, ["gd_br_mercado"], deadline=Deadline(None))
    assert [(s.window_start, s.window_end, s.truncated) for s in out] == [
        (w0, w1, True), (w0, w1 - timedelta(minutes=249), False)]
    assert g.fetch_gaps(lambda: nullcontext(con), "gd_br_mercado") == []


def test_gap_from_old_truncated_window_is_filled_next_run(env, monkeypatch):
    con, state, calls = env
    ins = "insert into bronze.news_fetch_log values ('gdelt', 'gd_br_mercado', ?, ?, ?, 'q', 200, ?, ?, 'f.json')"
    con.execute(ins, [datetime(2026, 11, 19), datetime(2026, 11, 20), datetime(2026, 11, 27), 3, False])
    con.execute(ins, [datetime(2026, 11, 20, 18), datetime(2026, 11, 21), datetime(2026, 11, 27), 250, True])
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    out = g.run(con, ["gd_br_mercado"], deadline=Deadline(None))
    assert [(s.window_start, s.window_end) for s in out] == [(datetime(2026, 11, 20), datetime(2026, 11, 20, 18))]
    assert g.run(con, ["gd_br_mercado"], deadline=Deadline(None)) == []  # hole closed


def test_failure_keeps_results_for_summary(env, monkeypatch, capsys):
    con, state, calls = env
    state["answer"] = lambda p: "Invalid query" if "sourcecountry:brazil" in p["query"] else body(art("https://x.com/a"))
    with pytest.raises(QueryFailures) as exc:
        g.run(con, ["gd_en_brazil", "gd_br_mercado"], deadline=Deadline(None))
    assert exc.value.results and {s.query_id for s in exc.value.results} == {"gd_en_brazil"}


def test_cli_prints_summary_on_failure(monkeypatch, tmp_path, capsys):
    stats = g.WindowStats("gd_en_brazil", datetime(2026, 11, 1), datetime(2026, 11, 2), 3, False,
                          g.UpsertCounts(), g.UpsertCounts())
    monkeypatch.setattr(g, "run_timelines", lambda db, **kw: (_ for _ in ()).throw(
        QueryFailures({"x/timelinetone": "GdeltQueryError"}, results=[("y", "timelinetone", 5, g.UpsertCounts())])))
    monkeypatch.setattr(g, "run", lambda db, *a, **kw: (_ for _ in ()).throw(
        QueryFailures({"gd_br_mercado": "GdeltQueryError"}, results=[stats])))
    assert g.main(["--db", str(tmp_path / "t.duckdb")]) == 1
    out = capsys.readouterr().out
    assert "query=gd_en_brazil windows=1" in out and "timeline query=y" in out and "FAILED" in out


def test_google_cli_exit_1_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(gg, "run", lambda *a, **k: (_ for _ in ()).throw(QueryFailures({"pt_cambio": "x"}, results=[])))
    assert gg.main(["--db", str(tmp_path / "t.duckdb")]) == 1


def test_timeline_deadline_split(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(g.time, "monotonic", c.monotonic)
    shared = Deadline(20)
    tl = g.timeline_deadline(shared)
    assert tl is not shared and tl.remaining() == pytest.approx(600)
    assert g.timeline_deadline(Deadline(5)).remaining() == pytest.approx(300)  # below the split floor: shared
    assert g.timeline_deadline(shared, 0.0) is shared
    unl = Deadline(None)
    assert g.timeline_deadline(unl) is unl


def test_timelines_stop_at_reserve_articles_still_run(monkeypatch, tmp_path):
    """429 forever on the timelines with 20 min: timelines stop at ~10 min, articles get the rest."""
    from tests.test_news_gdelt_budget import StatusSession
    from tests.test_news_gdelt import RATE_TEXT
    c = FakeClock()
    monkeypatch.setattr(g.time, "monotonic", c.monotonic)
    monkeypatch.setattr(g.time, "sleep", c.sleep)
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(g, "BRONZE_DIR", tmp_path / "data" / "bronze")
    s = StatusSession([], clock=c, cost_s=20.0,
                      by_params=lambda p: (429, RATE_TEXT) if p["mode"] != "artlist" else (200, "{}"))
    monkeypatch.setattr(g, "make_session", lambda: s)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    t0 = c.t
    with g.time_budget(20):
        try:
            g.run_timelines(con)
        except QueryFailures:
            pass
        t_tl = c.t - t0
        out = g.run(con, ["gd_br_mercado"])
    assert t_tl <= 600 + 6
    assert out, "articles got budget"


def test_run_all_budget_and_no_global(monkeypatch, tmp_path):
    assert not hasattr(run_all, "GDELT_MAX_MINUTES")
    seen = {}
    monkeypatch.setattr(g, "run_timelines", lambda con: seen.setdefault("tl", g._resolve_deadline(None, None)))
    monkeypatch.setattr(g, "run", lambda con: seen.setdefault("art", g._resolve_deadline(None, None)))
    run_all.run_gdelt(None, max_minutes=4)
    assert 0 < seen["tl"].remaining() <= 240 and seen["tl"] is seen["art"]
    seen.clear()
    run_all.run_gdelt(None)
    assert seen["tl"].remaining() == pytest.approx(1200, abs=5)


def test_retries_exhausted_is_typed(monkeypatch):
    class S:
        def get(self, url, params=None, timeout=None):
            from types import SimpleNamespace
            return SimpleNamespace(status_code=503, text="x", headers={}, url=url + "?api_key=SECRET")
    monkeypatch.setattr("ingestion.common.time.sleep", lambda s: None)
    with pytest.raises(RetriesExhausted) as exc:
        get_with_retry(S(), "https://x/y?api_key=SECRET", {}, policy=RetryPolicy(2, 0, 0))
    assert exc.value.last_error == "HTTP 503" and "SECRET" not in str(exc.value)
    assert isinstance(exc.value, RuntimeError)


# ---- reviewer additions --------------------------------------------------------------------------------

def test_gap_between_two_truncated_windows_is_listed_once(env):
    """fetch_gaps only reports holes right BEFORE a truncated window; overlapping/contiguous windows close them."""
    con, _, _ = env
    ins = "insert into bronze.news_fetch_log values ('gdelt', 'gd_br_mercado', ?, ?, ?, 'q', 200, ?, ?, 'f.json')"
    con.execute(ins, [datetime(2026, 11, 18), datetime(2026, 11, 19), datetime(2026, 11, 27), 3, False])
    con.execute(ins, [datetime(2026, 11, 19, 12), datetime(2026, 11, 20), datetime(2026, 11, 27), 250, True])
    con.execute(ins, [datetime(2026, 11, 20), datetime(2026, 11, 21), datetime(2026, 11, 27), 3, False])
    con.execute(ins, [datetime(2026, 11, 21, 6), datetime(2026, 11, 22), datetime(2026, 11, 27), 250, True])
    assert g.fetch_gaps(lambda: nullcontext(con), "gd_br_mercado") == [
        (datetime(2026, 11, 19), datetime(2026, 11, 19, 12)), (datetime(2026, 11, 21), datetime(2026, 11, 21, 6))]
    # a non-truncated window starting after a hole is not reported (not this function's business)
    con.execute(ins, [datetime(2026, 11, 23), datetime(2026, 11, 24), datetime(2026, 11, 27), 3, False])
    assert len(g.fetch_gaps(lambda: nullcontext(con), "gd_br_mercado")) == 2
    # filling the first hole closes it
    con.execute(ins, [datetime(2026, 11, 19), datetime(2026, 11, 19, 12), datetime(2026, 11, 28), 10, False])
    assert g.fetch_gaps(lambda: nullcontext(con), "gd_br_mercado") == [(datetime(2026, 11, 21), datetime(2026, 11, 21, 6))]


def test_dense_window_always_makes_progress(env, monkeypatch):
    """Every re-read returns 250 rows with the SAME oldest seendate: _ingest_covering must still end."""
    con, state, calls = env
    w0, w1 = datetime(2026, 11, 20), datetime(2026, 11, 21)
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [(w0, w1)])
    state["answer"] = lambda p: body(*_full(w1))  # covered start is always w1 - 249 min
    out = g.run(con, ["gd_br_mercado"], deadline=Deadline(None))
    assert out[-1].window_end <= w0 + timedelta(minutes=15) or not out[-1].truncated
    assert len(out) < 200


def test_throttled_incremental_still_backfills(env, monkeypatch):
    """A query whose incremental only got throttling (429) still runs its backfill; a real error does not."""
    con, state, calls = env
    from datetime import date
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [(datetime(2026, 11, 26), datetime(2026, 11, 27))])
    ins = "insert into bronze.news_fetch_log values ('gdelt', ?, ?, ?, ?, 'q', 200, ?, ?, 'f.json')"
    for q in ("gd_br_mercado", "gd_en_brazil"):
        con.execute(ins, [q, datetime(2026, 11, 25), datetime(2026, 11, 26), datetime(2026, 11, 26), 3, False])

    def raise_for(p):
        if p["startdatetime"] >= "20261126":  # incremental windows
            if "sourcecountry:brazil" in p["query"]:
                raise g.RetriesExhausted("https://x", 1, "HTTP 429")
            return "Invalid query"
        return body(art("https://x.com/old", seen="20261124T010000Z"))

    def fake(session, url, params, **kw):
        calls.append(dict(params))
        text = raise_for(params)
        return HttpResponse(200, url, "application/json", text)

    monkeypatch.setattr(g, "get_with_retry", fake)
    with pytest.raises(QueryFailures) as exc:
        g.run(con, ["gd_br_mercado", "gd_en_brazil"], backfill_since=date(2026, 11, 24), deadline=Deadline(None))
    backfilled = {s.query_id for s in exc.value.results if s.window_end <= datetime(2026, 11, 25)}
    throttled = set(exc.value.throttled)
    real = set(exc.value.real)
    assert throttled and real and throttled.isdisjoint(real)
    assert throttled <= backfilled
    assert not (real & backfilled)


def test_time_budget_scope_does_not_leak(monkeypatch):
    """The budget opened around news_gdelt is reset afterwards; other sources never see it."""
    assert g.active_budget() is None
    with run_all.gdelt_budget(5):
        assert g.active_budget() is not None
    assert g.active_budget() is None
    with run_all.gdelt_budget(0):  # 0 = unlimited, but still an explicit budget (not the 20-min default)
        assert g.active_budget().remaining() == float("inf")
        seen = {}
        monkeypatch.setattr(g, "run_timelines", lambda con: seen.setdefault("tl", g._resolve_deadline(None, None)))
        monkeypatch.setattr(g, "run", lambda con: seen.setdefault("art", g._resolve_deadline(None, None)))
        run_all.run_gdelt(None)
        assert seen["tl"].remaining() == float("inf")
    assert g.active_budget() is None


def test_run_all_main_opens_budget_only_for_gdelt(monkeypatch, tmp_path):
    seen = {}
    for name in list(run_all.SOURCES):
        monkeypatch.setitem(run_all.SOURCES, name, lambda con, n=name: seen.__setitem__(n, g.active_budget()))
    assert run_all.main(["--db", str(tmp_path / "t.duckdb"), "--gdelt-max-minutes", "3"]) == 0
    assert seen.pop("news_gdelt").remaining() == pytest.approx(180, abs=5)
    assert all(v is None for v in seen.values())
