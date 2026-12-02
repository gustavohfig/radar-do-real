"""Unit tests for ingestion.news_gdelt (no network; fake HTTP, in-memory DuckDB)."""

from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import date, datetime, timedelta

import duckdb
import pytest

from ingestion import bronze_upsert, common, news_gdelt as g
from ingestion.common import HttpResponse, RetryPolicy
from ingestion.news_common import ensure_tables

RATE_TEXT = "Please limit requests to one every 5 seconds or contact kalev.leetaru5@gmail.com for large queries."


def art(url: str, title: str = "Copom mantém Selic", seen: str = "20261120T101500Z") -> dict:
    return {"url": url, "url_mobile": "", "title": title, "seendate": seen, "socialimage": "",
            "domain": "valor.com.br", "language": "Portuguese", "sourcecountry": "Brazil"}


def body(*arts: dict) -> str:
    return json.dumps({"articles": list(arts)}, ensure_ascii=False)


# ---- parsing ---------------------------------------------------------------------

@pytest.mark.parametrize("text", ["{}", "", "  \n", " {} \n"])
def test_parse_body_no_match(text):
    assert g.parse_body(text) == []


@pytest.mark.parametrize("text", ["Invalid query: the specified phrase is too short.",
                                  "Your search contained an illegal character"])
def test_parse_body_error_text(text):
    with pytest.raises(g.GdeltQueryError, match="refused"):
        g.parse_body(text)


def test_parse_body_control_character_in_title():
    raw = '{"articles": [{"url": "https://x.com/a", "title": "Ir\x01 x Israel\tok", "seendate": "20261120T101500Z"}]}'
    [a] = g.parse_body(raw)
    assert a["title"] == "Ir\x01 x Israel\tok"


def test_parse_body_articles_not_list():
    with pytest.raises(ValueError, match="unexpected"):
        g.parse_body('{"articles": "oops"}')


def test_parse_body_truncated_json():
    with pytest.raises(ValueError):
        g.parse_body('{"articles": [{"url": "https://x.com/a"')


def test_is_rate_limit_text():
    assert g._is_rate_limit_text(RATE_TEXT)
    assert g._is_rate_limit_text("  please LIMIT requests ...")
    assert not g._is_rate_limit_text("{}")
    assert not g._is_rate_limit_text(body(art("https://x.com/a", title="Please limit requests")))


def test_parse_seendate():
    ts = g.parse_seendate("20241001T220000Z")
    assert ts == datetime(2024, 10, 1, 22, 0) and ts.tzinfo is None
    with pytest.raises(ValueError):
        g.parse_seendate("2024-10-01 22:00")


TONE = json.dumps({"query_details": {"title": "q", "date_resolution": "day"}, "timeline": [
    {"series": "Average Tone", "data": [{"date": "20170101T000000Z", "value": -1.25},
                                        {"date": "20170102T000000Z", "value": 0}]}]})
VOLRAW = json.dumps({"timeline": [
    {"series": "Article Count", "data": [{"date": "20170101T000000Z", "value": 12, "norm": 175000},
                                         {"date": "20170102T000000Z", "value": 0, "norm": 168000}]}]})


def test_parse_timeline_tone_without_norm():
    rows = g.parse_timeline(TONE, "gd_en_fed", "timelinetone")
    assert [(r["date"], r["value"], r["norm"], r["series"]) for r in rows] == [
        (date(2017, 1, 1), -1.25, None, "Average Tone"), (date(2017, 1, 2), 0.0, None, "Average Tone")]
    assert json.loads(rows[0]["record_raw"]) == {"date": "20170101T000000Z", "value": -1.25}


def test_parse_timeline_volraw_with_norm():
    rows = g.parse_timeline(VOLRAW, "gd_en_fed", "timelinevolraw")
    assert [(r["date"], r["value"], r["norm"]) for r in rows] == [
        (date(2017, 1, 1), 12.0, 175000), (date(2017, 1, 2), 0.0, 168000)]
    assert isinstance(rows[0]["norm"], int)


def test_parse_timeline_empty_and_error():
    assert g.parse_timeline("{}", "q", "timelinetone") == []
    assert g.parse_timeline("", "q", "timelinetone") == []
    assert g.parse_timeline('{"timeline": []}', "q", "timelinetone") == []
    with pytest.raises(g.GdeltQueryError):
        g.parse_timeline("Invalid query", "q", "timelinetone")


def test_build_row_and_rows():
    row = g.build_row(art("http://www.valor.com.br/a/?utm_source=x", title="  Copom  "), g.QUERIES["gd_br_mercado"])
    assert row["url_normalized"] == "https://valor.com.br/a"
    assert row["title"] == "Copom" and row["description"] is None
    assert row["published_at_utc"] == datetime(2026, 11, 20, 10, 15) and row["published_precision"] == "datetime"
    assert row["language"] == "Portuguese" and row["source_country"] == "Brazil"
    # a malformed article (empty title, missing seendate) is skipped, not fatal (dec/2026 backfill bug)
    rows = g.build_rows([art("https://x.com/a"), art("https://x.com/b", title="")],
                        g.QUERIES["gd_br_mercado"], datetime(2026, 11, 20))
    assert [r["url"] for r in rows] == ["https://x.com/a"]
    assert g.build_rows([{"url": "https://x.com/a", "title": "t"}], g.QUERIES["gd_br_mercado"],
                        datetime(2026, 11, 20)) == []


# ---- windows ---------------------------------------------------------------------

def test_floor_hours():
    ts = datetime(2026, 11, 27, 14, 37, 12, 5)
    assert g.floor_hours(ts, 24) == datetime(2026, 11, 27)
    assert g.floor_hours(ts, 168) == datetime(2026, 11, 27)
    assert g.floor_hours(ts, 6) == datetime(2026, 11, 27, 12)
    assert g.floor_hours(ts, 1) == datetime(2026, 11, 27, 14)


def test_forward_windows():
    start, now = datetime(2026, 11, 25), datetime(2026, 11, 27, 6, 30)
    assert g.forward_windows(start, now, 24) == [
        (datetime(2026, 11, 25), datetime(2026, 11, 26)),
        (datetime(2026, 11, 26), datetime(2026, 11, 27)),
        (datetime(2026, 11, 27), datetime(2026, 11, 27, 6, 30))]
    assert g.forward_windows(now, now, 24) == []
    assert g.forward_windows(now + timedelta(hours=1), now, 24) == []


# ---- HTTP retry loop (_get) -------------------------------------------------------

@pytest.fixture
def no_sleep(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(g.time, "sleep", sleeps.append)
    monkeypatch.setattr(common.time, "sleep", sleeps.append)
    return sleeps


def test_get_retries_rate_limit_text_with_200(monkeypatch, no_sleep):
    answers = [RATE_TEXT, RATE_TEXT, "{}"]
    calls = []

    def fake(session, url, params, **kw):
        calls.append(params)
        return HttpResponse(200, url, "text/plain", answers.pop(0))

    monkeypatch.setattr(g, "get_with_retry", fake)
    resp = g._get(None, g._Throttle(0), {"query": "q"}, "q")
    assert resp.text == "{}" and len(calls) == 3


def test_get_gives_up_on_persistent_rate_limit_text(monkeypatch, no_sleep):
    monkeypatch.setattr(g, "POLICY", RetryPolicy(attempts=3, base_delay_s=1, max_delay_s=1))
    calls = []
    monkeypatch.setattr(g, "get_with_retry",
                        lambda *a, **k: calls.append(1) or HttpResponse(200, "u", "text/plain", RATE_TEXT))
    with pytest.raises(RuntimeError, match="kept rate-limiting"):
        g._get(None, g._Throttle(0), {}, "q")
    assert len(calls) == 3  # bounded, no infinite loop


def test_http_429_is_bounded_by_policy(monkeypatch, no_sleep):
    """Real path: HTTP 429 handled inside common.get_with_retry with the module POLICY."""
    monkeypatch.setattr(g, "POLICY", RetryPolicy(attempts=4, base_delay_s=1, max_delay_s=1))
    n = {"calls": 0}

    class S:
        def get(self, url, params=None, timeout=None):
            n["calls"] += 1
            from types import SimpleNamespace
            return SimpleNamespace(status_code=429, text=RATE_TEXT, headers={"Content-Type": "text/plain"}, url=url)

    with pytest.raises(RuntimeError, match="after 4 attempts"):
        g._get(S(), g._Throttle(0), {}, "q")
    assert n["calls"] == 4


def test_throttle_spaces_requests(monkeypatch):
    clock = {"t": 100.0}
    sleeps = []
    monkeypatch.setattr(g.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(g.time, "sleep", lambda s: (sleeps.append(s), clock.__setitem__("t", clock["t"] + s)))
    th = g._Throttle(6.0)
    th.wait()
    clock["t"] += 1.0
    th.wait()
    assert sleeps == [pytest.approx(5.0)]


# ---- run / backfill / timelines (fake HTTP, in-memory DB) ------------------------------

@pytest.fixture
def env(monkeypatch, tmp_path, no_sleep):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(g, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(g, "MIN_INTERVAL_S", 0.0)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    state = {"calls": [], "fail": set(), "answer": lambda p: "{}"}

    def fake(session, url, params, **kw):
        state["calls"].append(dict(params))
        if params["query"] in state["fail"]:
            raise RuntimeError("GET failed after 12 attempts: HTTP 429")
        return HttpResponse(200, url, "application/json; charset=utf-8", state["answer"](params))

    monkeypatch.setattr(g, "get_with_retry", fake)
    yield con, state
    con.close()


def n(con, table):
    return con.execute(f"select count(*) from {table}").fetchall()[0][0]


def test_run_incremental_from_empty_log(env):
    con, state = env
    i = {"k": 0}

    def answer(p):
        i["k"] += 1
        return body(art(f"https://x.com/{i['k']}"), art("https://x.com/shared"))

    state["answer"] = answer
    out = g.run(con, ["gd_br_mercado"])
    assert 7 <= len(out) <= 8                         # last 7 days in 24 h windows (+ partial today)
    assert all(c["mode"] == "artlist" and c["maxrecords"] == "250" for c in state["calls"])
    assert n(con, "bronze.news") == len(out) + 1      # 'shared' stored once
    assert n(con, "bronze.news_query_hit") == len(out) + 1
    assert n(con, "bronze.news_fetch_log") == len(out)
    ws = [s.window_start for s in out]
    assert ws == sorted(ws) and ws[0].hour == 0


def test_run_resumes_from_last_window_minus_lookback(env):
    con, state = env
    g.run(con, ["gd_br_mercado"])
    [(hi,)] = con.execute("select max(window_end_utc) from bronze.news_fetch_log").fetchall()
    state["calls"].clear()
    out = g.run(con, ["gd_br_mercado"])
    assert out[0].window_start == g.floor_hours(hi - timedelta(hours=24), 24)
    assert len(out) <= 3


def test_run_raises_query_failures_after_committing_good_queries(env):
    con, state = env
    state["fail"] = {g.QUERIES["gd_br_mercado"].text}
    state["answer"] = lambda p: body(art("https://x.com/a"))
    with pytest.raises(g.QueryFailures) as exc:
        g.run(con, ["gd_br_mercado", "gd_en_brazil"])
    assert set(exc.value.failures) == {"gd_br_mercado"}
    assert con.execute("select distinct query_id from bronze.news_fetch_log").fetchall() == [("gd_en_brazil",)]
    assert n(con, "bronze.news") == 1


def test_query_error_text_fails_that_query_only(env):
    con, state = env
    state["answer"] = lambda p: ("Invalid query" if "sourcecountry:brazil" in p["query"]
                                 else body(art("https://x.com/a")))
    with pytest.raises(g.QueryFailures) as exc:
        g.run(con, ["gd_br_mercado", "gd_en_brazil"])
    assert "GdeltQueryError" in exc.value.failures["gd_br_mercado"]
    assert n(con, "bronze.news_fetch_log") >= 7


def _seed_log(con, qid, start, end):
    con.execute("insert into bronze.news_fetch_log values ('gdelt', ?, ?, ?, ?, 'q', 200, 0, false, 'f.json')",
                [qid, start, end, datetime(2026, 11, 27)])


def test_backfill_walks_back_from_min_window_start(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])  # isolate the backfill
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 20), datetime(2026, 11, 21))
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 22), datetime(2026, 11, 23))
    out = g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 11, 1))
    assert [(s.window_start, s.window_end) for s in out] == [
        (datetime(2026, 11, 13), datetime(2026, 11, 20)),
        (datetime(2026, 11, 6), datetime(2026, 11, 13)),
        (datetime(2026, 11, 1), datetime(2026, 11, 6))]       # clipped at the floor
    state["calls"].clear()
    assert g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 11, 1)) == []  # already at the floor
    assert state["calls"] == []


def test_backfill_resumes_after_interruption(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 20), datetime(2026, 11, 21))
    text = g.QUERIES["gd_br_mercado"].text
    seen = {"k": 0}

    def answer(p):
        seen["k"] += 1
        if seen["k"] == 2:
            raise RuntimeError("429 forever")
        return "{}"

    state["answer"] = answer
    with pytest.raises(g.QueryFailures):
        g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 10, 1))
    [(lo,)] = con.execute("select min(window_start_utc) from bronze.news_fetch_log").fetchall()
    assert lo == datetime(2026, 11, 13)
    state["answer"] = lambda p: "{}"
    out = g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 11, 6))
    assert [(s.window_start, s.window_end) for s in out] == [(datetime(2026, 11, 6), datetime(2026, 11, 13))]
    assert text  # query unchanged


def test_backfill_time_budget_zero_makes_no_backfill_request(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 20), datetime(2026, 11, 21))
    assert g.run(con, ["gd_br_mercado"], backfill_since=date(2020, 1, 1), max_minutes=0) == []
    assert state["calls"] == []


def test_backfill_floor_is_2017(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    _seed_log(con, "gd_br_mercado", datetime(2017, 1, 3), datetime(2017, 1, 4))
    out = g.run(con, ["gd_br_mercado"], backfill_since=date(2010, 1, 1))
    assert [(s.window_start, s.window_end) for s in out] == [(datetime(2017, 1, 1), datetime(2017, 1, 3))]


def test_run_timelines_writes_and_isolates_failures(env):
    con, state = env
    fed_text = g.TIMELINE_QUERIES["gd_en_fed"].text
    state["fail"] = {fed_text}
    state["answer"] = lambda p: TONE if p["mode"] == "timelinetone" else VOLRAW
    with pytest.raises(g.QueryFailures) as exc:
        g.run_timelines(con, ["gd_en_fed", "gd_en_dollar"], since=date(2017, 1, 1))
    assert set(exc.value.failures) == {"gd_en_fed/timelinetone", "gd_en_fed/timelinevolraw"}
    rows = con.execute("select query_id, mode, count(*) from bronze.news_gdelt_timeline group by all order by all").fetchall()
    assert rows == [("gd_en_dollar", "timelinetone", 2), ("gd_en_dollar", "timelinevolraw", 2)]


def test_run_timelines_reload_unchanged_and_start_from_lookback(env):
    con, state = env
    state["answer"] = lambda p: TONE if p["mode"] == "timelinetone" else VOLRAW
    first = g.run_timelines(con, ["gd_en_dollar"], since=date(2017, 1, 1))
    assert [c.inserted for *_, c in first] == [2, 2]
    state["calls"].clear()
    again = g.run_timelines(con, ["gd_en_dollar"])
    assert all(c.inserted == 0 and c.updated == 0 for *_, c in again)
    assert {c["startdatetime"] for c in state["calls"]} == {"20161226000000"}  # last (2017-01-02) - 7 days
    assert all(c["enddatetime"].endswith("235959") for c in state["calls"])


def test_run_timelines_query_error_text(env):
    con, state = env
    state["answer"] = lambda p: "Invalid query"
    with pytest.raises(g.QueryFailures) as exc:
        g.run_timelines(con, ["gd_en_dollar"], since=date(2026, 11, 1))
    assert all("GdeltQueryError" in v for v in exc.value.failures.values())
    con.execute(g.TIMELINE_DDL)  # with `since`, nothing created the table: the error came before any write
    assert n(con, "bronze.news_gdelt_timeline") == 0


def test_timeline_points_after_end_are_dropped(env):
    con, state = env
    state["answer"] = lambda p: TONE
    count, c = g.ingest_timeline(lambda: nullcontext(con), None, g._Throttle(0), g.TIMELINE_QUERIES["gd_en_dollar"],
                                 "timelinetone", date(2016, 12, 1), date(2017, 1, 1))
    assert count == 2 and c.inserted == 1


def test_catalogs():
    assert set(g.QUERIES) <= set(g.TIMELINE_QUERIES)
    for q in g.TIMELINE_QUERIES.values():
        assert all(ch.isascii() for ch in q.text), f"{q.query_id}: accents break GDELT queries"
