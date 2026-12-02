"""Malformed news items are skipped, not fatal (GDELT backfill bug, dec/2026), unless most of a window is bad.

Regression: gd_br_mercado window starting 2026-06-19 returned 250 articles; #178 (aplateia.com.br) had
title ''. build_rows used to raise, the window was never logged, and every backfill run re-read it and failed.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from ingestion import news_common, news_gdelt as g
from ingestion.bronze_upsert import UpsertCounts
from ingestion.news_common import Deadline, check_bad_item_share
from tests.test_news_gdelt import art, body
from tests.test_news_gdelt_budget import db, env, n  # noqa: F401  (pytest fixtures)

Q = g.QUERIES["gd_br_mercado"]
START, END = datetime(2026, 6, 19), datetime(2026, 6, 26)

# The real record (run 46830858997), verbatim from the GDELT response.
REAL_BAD = {"url": "https://www.aplateia.com.br/2026/06/196989/", "url_mobile": "", "title": "",
            "seendate": "20260622T141500Z",
            "socialimage": "https://www.aplateia.com.br/wp-content/uploads/2026/06/"
                           "WhatsApp-Image-2026-06-22-at-09.01.58-10.jpeg",
            "domain": "aplateia.com.br", "language": "Portuguese", "sourcecountry": "Brazil"}


def _seen(i: int) -> str:
    """Newest first, 30 min apart, all inside [START, END)."""
    return (END - timedelta(minutes=30 * (i + 1))).strftime("%Y%m%dT%H%M%SZ")


def _window(bad_at: int | None = 178, bad: dict | None = None, total: int = 250) -> list:
    arts = [art(f"https://valor.com.br/n/{i}", title=f"Dólar {i}", seen=_seen(i)) for i in range(total)]
    if bad_at is not None:
        arts[bad_at] = bad if bad is not None else REAL_BAD
    return arts


# ---- regression with the real record --------------------------------------------------------------

def test_real_record_is_skipped_and_window_kept(caplog) -> None:
    arts = _window()
    with caplog.at_level("WARNING"):
        rows = g.build_rows(arts, Q, START)
    assert len(rows) == 249
    assert "aplateia" not in {r["domain"] for r in rows}
    assert "article #178 skipped (malformed" in caplog.text and "aplateia.com.br" in caplog.text


def test_real_window_end_to_end_logs_truncated_window(env) -> None:  # noqa: F811
    con, state = env
    arts = _window()
    state["answer"] = lambda p: body(*arts)
    stats = g.ingest_window(g.conn_factory(con), None, g._Throttle(0), Q, START, END, Deadline(None))
    assert (stats.items, stats.skipped, stats.truncated) == (250, 1, True)
    assert stats.news.inserted == 249 and n(con, "bronze.news") == 249
    # the fetch log keeps the RAW item count: 250 = cap, so the window still counts as truncated
    log = con.execute("select item_count, truncated, window_start_utc from bronze.news_fetch_log").fetchall()
    assert log == [(250, True, stats.covered_start)]
    assert stats.covered_start == datetime.strptime(_seen(249), "%Y%m%dT%H%M%SZ")
    # a second run does not fail on the same window any more (idempotent, nothing new)
    again = g.ingest_window(g.conn_factory(con), None, g._Throttle(0), Q, START, END, Deadline(None))
    assert again.news.inserted == 0 and n(con, "bronze.news") == 249


# ---- parametrized malformed items -----------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {**REAL_BAD},                                          # title ''
    {k: v for k, v in REAL_BAD.items() if k != "title"},   # title missing
    {**REAL_BAD, "title": "   "},                          # title blank
    {**REAL_BAD, "title": None},
    {**REAL_BAD, "title": "ok", "url": ""},                # url empty
    {**REAL_BAD, "title": "ok", "url": None},
    {**REAL_BAD, "title": "ok", "url": 123},               # url not a string
    {k: v for k, v in {**REAL_BAD, "title": "ok"}.items() if k != "url"},
    {**REAL_BAD, "title": "ok", "seendate": "not-a-date"},
    {k: v for k, v in {**REAL_BAD, "title": "ok"}.items() if k != "seendate"},
    {**REAL_BAD, "title": "ok", "seendate": None},
    "a string, not an object",
    None,
    ["a", "list"],
    {**REAL_BAD, "title": "ok", "url": "http://x.com:abc/bad"},  # bad URL: the pre-existing skip
])
def test_malformed_item_is_skipped(bad) -> None:
    arts = [art("https://valor.com.br/a"), bad, art("https://valor.com.br/b")]
    rows = g.build_rows(arts, Q, START)
    assert [r["url"] for r in rows] == ["https://valor.com.br/a", "https://valor.com.br/b"]


# ---- majority rule ----------------------------------------------------------------------------------

@pytest.mark.parametrize("n_items, n_bad, fails", [
    (250, 1, False), (10, 5, False), (10, 6, True), (5, 3, True), (5, 2, False),
    (4, 4, False),   # below MIN_ITEMS_FOR_BAD_SHARE: a tiny window is never judged a format change
    (1, 1, False), (0, 0, False), (250, 126, True),
])
def test_check_bad_item_share(n_items: int, n_bad: int, fails: bool) -> None:
    if fails:
        with pytest.raises(ValueError, match="malformed"):
            check_bad_item_share(n_items, n_bad, "q 2026-06-19")
    else:
        check_bad_item_share(n_items, n_bad, "q 2026-06-19")


def test_constants_are_the_documented_ones() -> None:
    assert news_common.MAX_BAD_ITEM_SHARE == 0.5 and news_common.MIN_ITEMS_FOR_BAD_SHARE == 5


def test_majority_malformed_window_fails_and_is_not_logged(env) -> None:  # noqa: F811
    con, state = env
    arts = [art(f"https://valor.com.br/{i}", title="" if i < 4 else "ok") for i in range(6)]  # 4 of 6 bad
    state["answer"] = lambda p: body(*arts)
    with pytest.raises(ValueError, match="4 of 6 items malformed"):
        g.ingest_window(g.conn_factory(con), None, g._Throttle(0), Q, START, END, Deadline(None))
    assert n(con, "bronze.news") == 0 and n(con, "bronze.news_fetch_log") == 0  # re-read next run


def test_majority_malformed_is_a_real_error_in_run(env) -> None:  # noqa: F811
    con, state = env
    state["answer"] = lambda p: body(*[art(f"https://x.com/{i}", title="") for i in range(5)])
    with pytest.raises(g.QueryFailures) as exc:
        g.run(con, ["gd_br_mercado"], deadline=Deadline(None))
    assert exc.value.real  # exit 1: a format change must not be silent


# ---- wrong shape still fails --------------------------------------------------------------------------

@pytest.mark.parametrize("text", ['{"articles": "nope"}', '{"articles": 5}', "[1, 2, 3]", '{"articles": [',
                                  "<html>captcha</html>"])
def test_wrong_shape_still_fails_the_window(env, text: str) -> None:  # noqa: F811
    con, state = env
    state["answer"] = lambda p: text
    with pytest.raises(Exception):
        g.ingest_window(g.conn_factory(con), None, g._Throttle(0), Q, START, END, Deadline(None))
    assert n(con, "bronze.news_fetch_log") == 0


# ---- covered_start with a bad seendate ----------------------------------------------------------------

def test_covered_start_ignores_invalid_seendate_and_stays_conservative() -> None:
    arts = _window(bad_at=249, bad={**REAL_BAD, "title": "ok", "seendate": "garbage"})
    # the oldest valid seendate is #248: the unparseable one cannot pull coverage further back
    assert g.covered_start(arts, START) == datetime.strptime(_seen(248), "%Y%m%dT%H%M%SZ")
    arts = _window(bad_at=249, bad={k: v for k, v in REAL_BAD.items() if k != "seendate"})
    assert g.covered_start(arts, START) == datetime.strptime(_seen(248), "%Y%m%dT%H%M%SZ")


def test_covered_start_keeps_valid_seendate_of_item_skipped_for_other_reasons() -> None:
    # the API did return the empty-title article at that instant: coverage down to it is real
    arts = _window(bad_at=249, bad={**REAL_BAD, "seendate": _seen(249)})
    assert g.covered_start(arts, START) == datetime.strptime(_seen(249), "%Y%m%dT%H%M%SZ")


def test_covered_start_untruncated_and_all_invalid() -> None:
    assert g.covered_start(_window(bad_at=None, total=10), START) == START  # < cap: the whole window is covered
    bad = [{**REAL_BAD, "seendate": "x"} for _ in range(250)]
    assert g.covered_start(bad, START) == START  # (build_rows fails such a window by the majority rule)
    with pytest.raises(ValueError, match="malformed"):
        g.build_rows(bad, Q, START)


# ---- CLI skipped= -------------------------------------------------------------------------------------

def test_cli_prints_skipped(monkeypatch, tmp_path, capsys) -> None:
    stats = [g.WindowStats("gd_br_mercado", START, END, 250, True, UpsertCounts(inserted=249),
                           UpsertCounts(inserted=249), START, skipped=1),
             g.WindowStats("gd_br_mercado", START - timedelta(days=7), START, 10, False, UpsertCounts(),
                           UpsertCounts(), None, skipped=2)]
    monkeypatch.setattr(g, "run", lambda *a, **k: stats)
    code = g.main(["--db", str(tmp_path / "t.duckdb"), "--skip-timelines", "--queries", "gd_br_mercado"])
    out = capsys.readouterr().out
    assert code == 0
    assert "query=gd_br_mercado windows=2 truncated=1 items=260 skipped=3 news_inserted=249" in out
