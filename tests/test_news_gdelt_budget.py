"""Re-review of the Phase 4 fix (no network): Deadline and the single retry level,
throttling vs real errors (exit codes), bad URL skipped, bronze written before parse,
truncated backfill windows."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import duckdb
import pytest

from ingestion import bronze_upsert, news_gdelt as g
from ingestion.common import HttpError, HttpResponse
from ingestion.news_common import Deadline, ensure_tables
from tests.test_news_gdelt import RATE_TEXT, TONE, VOLRAW, art, body


class FakeClock:
    """time.monotonic/time.sleep on a virtual clock (sleep advances it and is recorded)."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += max(0.0, s)


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(g.time, "monotonic", c.monotonic)  # the same `time` module everywhere
    monkeypatch.setattr(g.time, "sleep", c.sleep)
    return c


class StatusSession:
    """Exercises the real common.get_with_retry: answers canned (status, text) pairs
    (the last one repeats); optionally each request costs `cost_s` on the fake clock."""

    def __init__(self, answers, clock: FakeClock | None = None, cost_s: float = 0.0, by_params=None) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []
        self.clock, self.cost_s, self.by_params = clock, cost_s, by_params

    def get(self, url, params=None, timeout=None):
        params = dict(params or {})
        self.calls.append({"params": params, "timeout": timeout})
        if self.clock is not None:  # a slow server answers at most at the client timeout
            self.clock.t += self.cost_s if timeout is None else min(self.cost_s, timeout)
        if self.by_params is not None:
            status, text = self.by_params(params)
        else:
            status, text = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return SimpleNamespace(status_code=status, text=text, headers={"Content-Type": "text/plain"}, url=url)


# ---- _get: one retry level, bounded, deadline-aware -------------------------------------

def test_429_forever_is_exactly_policy_attempts_then_throttled(clock):
    s = StatusSession([(429, RATE_TEXT)])
    with pytest.raises(g.Throttled) as exc:
        g._get(s, g._Throttle(0), {"query": "q"}, "q", Deadline(None))
    assert not isinstance(exc.value, g.DeadlineReached)
    assert len(s.calls) == g.POLICY.attempts == 8      # no nesting (was 12 x 12)
    assert len(clock.sleeps) == g.POLICY.attempts - 1  # waits only between attempts
    assert all(7.5 <= w <= 60 for w in clock.sleeps)


def test_rate_limit_text_with_200_and_5xx_share_the_same_attempts(clock):
    s = StatusSession([(200, RATE_TEXT), (503, "busy"), (200, RATE_TEXT), (200, "{}")])
    assert g._get(s, g._Throttle(0), {}, "q", Deadline(None)).text == "{}"
    assert len(s.calls) == 4


def test_other_4xx_raises_at_once(clock):
    s = StatusSession([(400, "bad request")])
    with pytest.raises(HttpError):
        g._get(s, g._Throttle(0), {}, "q", Deadline(None))
    assert len(s.calls) == 1


def test_deadline_shorter_than_next_wait_stops_after_one_call(clock):
    s = StatusSession([(429, RATE_TEXT)])
    with pytest.raises(g.DeadlineReached):
        g._get(s, g._Throttle(0), {}, "q", Deadline(5 / 60))  # 5 s left; first wait is 7.5-15 s
    assert len(s.calls) == 1 and clock.sleeps == []


def test_expired_deadline_makes_no_call(clock):
    d = Deadline(1 / 60)
    clock.t += 120
    s = StatusSession([(200, "{}")])
    with pytest.raises(g.DeadlineReached):
        g._get(s, g._Throttle(0), {}, "q", d)
    assert s.calls == []


def test_request_timeout_is_capped_by_remaining_budget(clock):
    s = StatusSession([(200, "{}")])
    g._get(s, g._Throttle(0), {}, "q", Deadline(0.5))  # 30 s left
    assert s.calls[0]["timeout"] == pytest.approx(30.0)
    s2 = StatusSession([(200, "{}")])
    g._get(s2, g._Throttle(0), {}, "q", Deadline(None))
    assert s2.calls[0]["timeout"] == g.REQUEST_TIMEOUT_S


def test_retries_end_within_the_budget(clock):
    """429 forever, each request takes 20 s, 3-minute budget: DeadlineReached, never past it."""
    s = StatusSession([(429, RATE_TEXT)], clock=clock, cost_s=20.0)
    t0 = clock.t
    with pytest.raises(g.DeadlineReached):
        g._get(s, g._Throttle(6.0), {}, "q", Deadline(3))
    # an in-flight request is not interrupted, but its timeout is capped by the time left
    # (minimum 5 s): the overrun is at most 5 s
    assert clock.t - t0 <= 180 + 5 + 1e-6
    assert len(s.calls) < g.POLICY.attempts


def test_deadline_reached_is_a_throttled_subclass():
    assert issubclass(g.DeadlineReached, g.Throttled)


# ---- shared budget, outcomes of run()/run_timelines() --------------------------------------

@pytest.fixture
def db(monkeypatch, tmp_path):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(g, "BRONZE_DIR", tmp_path / "data" / "bronze")
    monkeypatch.setattr(g, "MIN_INTERVAL_S", 0.0)
    con = duckdb.connect(":memory:")
    ensure_tables(con)
    yield con
    con.close()


def n(con, table):
    return con.execute(f"select count(*) from {table}").fetchall()[0][0]


def _by_mode(p):
    return 200, {"timelinetone": TONE, "timelinevolraw": VOLRAW}.get(p["mode"], "{}")


def test_time_budget_is_shared_by_timelines_and_articles(db, clock, monkeypatch):
    s = StatusSession([], clock=clock, cost_s=70.0, by_params=_by_mode)  # every request takes 70 s
    monkeypatch.setattr(g, "make_session", lambda: s)
    with g.time_budget(2):  # 120 s for both steps
        g.run_timelines(db, ["gd_en_dollar"], since=date(2017, 1, 1))
        out = g.run(db, ["gd_br_mercado"])
    assert [c["params"]["mode"] for c in s.calls] == ["timelinetone", "timelinevolraw"]  # no artlist left
    assert out == [] and n(db, "bronze.news_fetch_log") == 0
    assert n(db, "bronze.news_gdelt_timeline") == 4


def test_resolve_deadline_precedence(clock):
    d = Deadline(1)
    with g.time_budget(30) as active:
        assert g._resolve_deadline(d, None) is d
        assert g._resolve_deadline(None, None) is active
        assert g._resolve_deadline(None, 5).remaining() == pytest.approx(300)
    assert g._resolve_deadline(None, None).remaining() == float("inf")  # reset after the block


def test_run_deadline_reached_returns_committed_without_error(db, clock, monkeypatch):
    s = StatusSession([(200, body(art("https://x.com/a")))], clock=clock, cost_s=50.0)
    monkeypatch.setattr(g, "make_session", lambda: s)
    out = g.run(db, ["gd_br_mercado", "gd_en_brazil"], deadline=Deadline(2))
    assert 1 <= len(out) < 8 and {st.query_id for st in out} == {"gd_br_mercado"}
    assert n(db, "bronze.news_fetch_log") == len(out)


def test_run_timelines_deadline_reached_no_error(db, clock, monkeypatch):
    s = StatusSession([], clock=clock, cost_s=100.0, by_params=_by_mode)
    monkeypatch.setattr(g, "make_session", lambda: s)
    out = g.run_timelines(db, ["gd_en_dollar", "gd_en_fed"], since=date(2017, 1, 1), deadline=Deadline(2))
    assert len(out) == 2 and len(s.calls) == 2


def test_run_throttled_query_is_transient_and_others_go_on(db, clock, monkeypatch):
    def by_query(p):
        return (429, RATE_TEXT) if "sourcecountry:brazil" in p["query"] else (200, "{}")

    s = StatusSession([], by_params=by_query)
    monkeypatch.setattr(g, "make_session", lambda: s)
    with pytest.raises(g.QueryFailures) as exc:
        g.run(db, ["gd_br_mercado", "gd_en_brazil"], deadline=Deadline(None))
    assert exc.value.throttled == {"gd_br_mercado"} and exc.value.real == {}
    assert db.execute("select distinct query_id from bronze.news_fetch_log").fetchall() == [("gd_en_brazil",)]
    assert sum("sourcecountry:brazil" in c["params"]["query"] for c in s.calls) == g.POLICY.attempts


def test_run_timelines_real_and_throttled_are_separated(db, clock, monkeypatch):
    def by_query(p):
        if "dollar index" in p["query"]:
            return 429, RATE_TEXT
        return 200, "Invalid query"

    monkeypatch.setattr(g, "make_session", lambda: StatusSession([], by_params=by_query))
    with pytest.raises(g.QueryFailures) as exc:
        g.run_timelines(db, ["gd_en_dollar", "gd_en_fed"], since=date(2026, 11, 1), deadline=Deadline(None))
    assert exc.value.throttled == {"gd_en_dollar/timelinetone", "gd_en_dollar/timelinevolraw"}
    assert set(exc.value.real) == {"gd_en_fed/timelinetone", "gd_en_fed/timelinevolraw"}


# ---- CLI exit codes --------------------------------------------------------------------------

def _cli(monkeypatch, tmp_path, tl_exc=None, art_exc=None, minutes="7"):
    seen = {}

    def fake_tl(db, deadline=None, **kw):
        seen["tl"] = deadline
        if tl_exc:
            raise tl_exc
        return []

    def fake_run(db, *a, deadline=None, **kw):
        seen["art"] = deadline
        if art_exc:
            raise art_exc
        return []

    monkeypatch.setattr(g, "run_timelines", fake_tl)
    monkeypatch.setattr(g, "run", fake_run)
    return g.main(["--db", str(tmp_path / "t.duckdb"), "--max-minutes", minutes]), seen


def test_cli_only_throttling_exit_0(monkeypatch, tmp_path, capsys):
    code, seen = _cli(monkeypatch, tmp_path,
                      tl_exc=g.QueryFailures({"gd_en_fed/timelinetone": "Throttled"}, {"gd_en_fed/timelinetone"}),
                      art_exc=g.QueryFailures({"gd_br_mercado": "Throttled"}, {"gd_br_mercado"}))
    assert code == 0
    out = capsys.readouterr().out
    assert "WARNING: throttled" in out and "FAILED" not in out
    assert seen["tl"] is seen["art"] and seen["tl"].remaining() <= 7 * 60  # one budget for the run


def test_cli_real_error_exit_1(monkeypatch, tmp_path, capsys):
    code, _ = _cli(monkeypatch, tmp_path,
                   art_exc=g.QueryFailures({"gd_br_mercado": "GdeltQueryError: bad", "gd_en_brazil": "Throttled"},
                                           {"gd_en_brazil"}))
    assert code == 1
    failed = capsys.readouterr().out.split("FAILED", 1)[1]
    assert "gd_br_mercado" in failed and "gd_en_brazil" not in failed


def test_cli_max_minutes_zero_is_unlimited(monkeypatch, tmp_path):
    code, seen = _cli(monkeypatch, tmp_path, minutes="0")
    assert code == 0 and seen["tl"].remaining() == float("inf")


def test_cli_default_budget_is_20_minutes():
    assert g.parse_args([]).max_minutes == g.DEFAULT_MAX_MINUTES == 20


# ---- bad URL / bronze before parse / truncated backfill --------------------------------------------

@pytest.fixture
def env(db, monkeypatch):
    state = {"answer": lambda p: "{}"}
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    monkeypatch.setattr(g, "get_with_retry",
                        lambda session, url, params, **kw: HttpResponse(200, url, "application/json",
                                                                        state["answer"](params)))
    return db, state


def _seed_log(con, qid, start, end):
    con.execute("insert into bronze.news_fetch_log values ('gdelt', ?, ?, ?, ?, 'q', 200, 0, false, 'f.json')",
                [qid, start, end, datetime(2026, 11, 27)])


def test_bad_url_article_is_skipped_not_fatal(env):
    con, state = env
    state["answer"] = lambda p: body(art("https://x.com/ok"), art("http://x.com:abc/bad"), art("no-host"))
    out = g.run(con, ["gd_br_mercado"], deadline=Deadline(None))
    assert out and all(st.skipped == 2 and st.items == 3 for st in out)
    assert n(con, "bronze.news") == 1


def test_article_without_title_is_skipped_and_window_logged(env):
    con, state = env
    state["answer"] = lambda p: body(art("https://x.com/ok"), art("https://x.com/empty", title=""))
    out = g.run(con, ["gd_br_mercado"], deadline=Deadline(None))  # no QueryFailures any more
    assert out and all(st.items == 2 and st.skipped == 1 for st in out)
    assert n(con, "bronze.news") == 1
    assert con.execute("select count(*), min(item_count), bool_or(truncated) from bronze.news_fetch_log"
                       ).fetchone() == (len(out), 2, False)  # the window is logged: not re-read forever


def test_bronze_is_written_before_parse_error(env, tmp_path):
    con, state = env
    state["answer"] = lambda p: "Invalid query: phrase too short"
    with pytest.raises(g.QueryFailures) as exc:
        g.run(con, ["gd_br_mercado"], deadline=Deadline(None))
    assert exc.value.real  # a refused query is a real error (exit 1)
    files = list((tmp_path / "data" / "bronze" / "news_gdelt").rglob("*.json"))
    assert len(files) == 1
    meta = json.loads(files[0].read_text(encoding="utf-8"))
    assert meta["metadata"]["record_count"] is None
    assert meta["metadata"]["parse_error"].startswith("GdeltQueryError")
    assert meta["response"]["body"] == "Invalid query: phrase too short"
    assert n(con, "bronze.news_fetch_log") == 0  # not logged: re-requested next run


def test_timeline_bronze_written_before_parse_error(env, tmp_path):
    con, state = env
    state["answer"] = lambda p: '{"timeline": [{"series": "x"}]}'  # no "data" -> KeyError
    with pytest.raises(g.QueryFailures):
        g.run_timelines(con, ["gd_en_dollar"], since=date(2026, 11, 1), deadline=Deadline(None))
    files = list((tmp_path / "data" / "bronze" / "news_gdelt_timeline").rglob("*.json"))
    assert len(files) == 2
    assert all(json.loads(f.read_text(encoding="utf-8"))["metadata"]["parse_error"].startswith("KeyError")
               for f in files)


def _arts_back_from(newest: datetime, count: int, step_min: int = 15) -> list[dict]:
    return [art(f"https://x.com/{newest:%Y%m%d}/{i}",
                seen=(newest - timedelta(minutes=step_min * i)).strftime("%Y%m%dT%H%M%SZ"))
            for i in range(count)]


def test_covered_start():
    start = datetime(2026, 11, 13)
    assert g.covered_start([art("https://x.com/a")], start) == start  # not truncated
    full = _arts_back_from(datetime(2026, 11, 19, 23, 45), g.MAX_RECORDS)
    assert g.covered_start(full, start) == datetime(2026, 11, 17, 9, 30)


def test_truncated_backfill_window_moves_cursor_to_oldest_and_halves(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 20), datetime(2026, 11, 21))

    def answer(p):
        if p["startdatetime"] == "20261113000000":  # first weekly window hits the 250 cap
            return body(*_arts_back_from(datetime(2026, 11, 19, 23, 45), g.MAX_RECORDS))
        return "{}"

    state["answer"] = answer
    out = g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 11, 12), deadline=Deadline(None))
    oldest = datetime(2026, 11, 17, 9, 30)
    windows = [(s.window_start, s.window_end, s.truncated) for s in out]
    assert windows[0] == (datetime(2026, 11, 13), datetime(2026, 11, 20), True)
    assert out[0].covered_start == oldest
    assert windows[1] == (oldest - timedelta(hours=84), oldest, False)  # cursor = oldest, window halved
    assert windows[-1][0] == datetime(2026, 11, 12)
    for (_, end, _), (start_prev, _, _) in zip(windows[2:], windows[1:-1]):
        assert end == start_prev  # contiguous: no hole
    [(logged,)] = con.execute("select window_start_utc from bronze.news_fetch_log where truncated").fetchall()
    assert logged == oldest  # the fetch log stores the COVERED window
    [(lo,)] = con.execute("select min(window_start_utc) from bronze.news_fetch_log").fetchall()
    assert lo == datetime(2026, 11, 12)


def test_truncated_window_halving_has_a_floor(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 20), datetime(2026, 11, 21))
    k = {"n": 0}

    def answer(p):
        k["n"] += 1
        if k["n"] > 60:
            raise AssertionError("backfill does not progress")
        end = datetime.strptime(p["enddatetime"], "%Y%m%d%H%M%S")
        return body(*_arts_back_from(end, g.MAX_RECORDS, step_min=1))  # always truncated, ~4 h covered

    state["answer"] = answer
    out = g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 11, 15), deadline=Deadline(None))
    spans = [(s.window_end - s.window_start) for s in out[:-1]]  # the last one is clipped at the floor
    assert spans[:5] == [timedelta(hours=h) for h in (120, 84, 42, 21, 10)]  # first clipped at 11-15
    assert min(spans) == timedelta(hours=g.MIN_BACKFILL_WINDOW_HOURS)       # halving stops at 6 h
    assert out[-1].window_start == datetime(2026, 11, 15)  # reached the floor
    assert k["n"] <= 60


def test_truncated_window_same_seendate_still_progresses(env, monkeypatch):
    con, state = env
    monkeypatch.setattr(g, "forward_windows", lambda s, now, h: [])
    _seed_log(con, "gd_br_mercado", datetime(2026, 11, 20), datetime(2026, 11, 21))
    k = {"n": 0}

    def answer(p):
        k["n"] += 1
        if k["n"] > 400:
            raise AssertionError("backfill does not progress")
        end = datetime.strptime(p["enddatetime"], "%Y%m%d%H%M%S").strftime("%Y%m%dT%H%M%SZ")
        return body(*[art(f"https://x.com/{k['n']}/{i}", seen=end) for i in range(g.MAX_RECORDS)])

    state["answer"] = answer
    g.run(con, ["gd_br_mercado"], backfill_since=date(2026, 11, 19), deadline=Deadline(None))
    assert k["n"] <= 400
