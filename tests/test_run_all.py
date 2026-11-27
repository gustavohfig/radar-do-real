"""Unit tests for ingestion.run_all (no network; sources mocked)."""

from __future__ import annotations

import pytest

from ingestion import bcb_sgs, run_all


@pytest.fixture
def fake_sources(monkeypatch):
    calls: list[str] = []

    def ok(name):
        return lambda con: calls.append(name)

    def boom(con):
        calls.append("fred")
        raise RuntimeError("FRED_API_KEY is not set")

    monkeypatch.setattr(run_all, "SOURCES", {"bcb_sgs": ok("bcb_sgs"), "bcb_focus": ok("bcb_focus"),
                                             "fred": boom, "yahoo": ok("yahoo")})
    return calls


def test_one_failing_source_does_not_stop_others(fake_sources, tmp_path, capsys, caplog):
    code = run_all.main(["--db", str(tmp_path / "t.duckdb")])
    assert code == 1
    assert fake_sources == ["bcb_sgs", "bcb_focus", "fred", "yahoo"]
    out = capsys.readouterr().out
    assert "failed=['fred']" in out
    assert "source fred FAILED" in caplog.text


def test_all_ok_exit_zero_and_only(fake_sources, tmp_path):
    assert run_all.main(["--db", str(tmp_path / "t.duckdb"), "--only", "yahoo", "bcb_focus"]) == 0
    assert fake_sources == ["yahoo", "bcb_focus"]


def test_only_rejects_unknown_source(tmp_path):
    with pytest.raises(SystemExit):
        run_all.main(["--db", str(tmp_path / "t.duckdb"), "--only", "nope"])


def test_run_sgs_all_catalog_series_with_pause(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(run_all.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(bcb_sgs, "ensure_table", lambda con: None)
    monkeypatch.setattr(bcb_sgs, "ingest_series", lambda con, s, code, start, end: calls.append((code, start)))
    run_all.run_sgs(None)
    assert [c for c, _ in calls] == [1, 10813, 432, 11, 1178, 12, 433, 13621]
    assert all(start is None for _, start in calls)  # incremental
    assert sleeps == [run_all.SGS_PAUSE_S] * 7


def test_sources_catalog():
    assert list(run_all.SOURCES) == ["bcb_sgs", "bcb_focus", "fred", "yahoo"]


# ---- per-series isolation inside SGS ----------------------------------------------

@pytest.fixture
def sgs_failing(monkeypatch):
    """ingest_series fails for 432 and 12; sleeps recorded instead of slept."""
    calls, sleeps = [], []
    monkeypatch.setattr(run_all.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(bcb_sgs, "ensure_table", lambda con: None)

    def fake(con, session, code, start, end):
        calls.append(code)
        if code in (432, 12):
            raise RuntimeError(f"WAF ban on {code}")

    monkeypatch.setattr(bcb_sgs, "ingest_series", fake)
    return calls, sleeps


def test_run_sgs_isolates_failures_and_pauses_longer_after_one(sgs_failing, caplog):
    calls, sleeps = sgs_failing
    with pytest.raises(run_all.SgsSeriesFailed, match=r"\[432, 12\]"):
        run_all.run_sgs(None)
    assert calls == [1, 10813, 432, 11, 1178, 12, 433, 13621]  # every series still attempted, in order
    assert sleeps == [20, 20, 120, 20, 20, 120, 20]
    n, f = run_all.SGS_PAUSE_S, run_all.SGS_PAUSE_AFTER_FAILURE_S
    assert sleeps == [n, n, f, n, n, f, n]
    assert "SGS series 432 FAILED" in caplog.text and "SGS series 12 FAILED" in caplog.text


def test_run_sgs_last_series_failing_still_raises(monkeypatch):
    monkeypatch.setattr(run_all.time, "sleep", lambda s: None)
    monkeypatch.setattr(bcb_sgs, "ensure_table", lambda con: None)

    def fake(con, session, code, start, end):
        if code == 13621:
            raise RuntimeError("x")

    monkeypatch.setattr(bcb_sgs, "ingest_series", fake)
    with pytest.raises(run_all.SgsSeriesFailed, match=r"\[13621\]"):
        run_all.run_sgs(None)


def test_run_sgs_keyboard_interrupt_is_not_swallowed(monkeypatch):
    calls = []
    monkeypatch.setattr(run_all.time, "sleep", lambda s: None)
    monkeypatch.setattr(bcb_sgs, "ensure_table", lambda con: None)

    def fake(con, session, code, start, end):
        calls.append(code)
        if code == 432:
            raise KeyboardInterrupt

    monkeypatch.setattr(bcb_sgs, "ingest_series", fake)
    with pytest.raises(KeyboardInterrupt):
        run_all.run_sgs(None)
    assert calls == [1, 10813, 432]


def test_main_only_bcb_sgs_with_failing_series_exits_1(sgs_failing, tmp_path, capsys, caplog):
    calls, _ = sgs_failing
    assert run_all.main(["--only", "bcb_sgs", "--db", str(tmp_path / "t.duckdb")]) == 1
    assert len(calls) == 8
    assert "failed=['bcb_sgs']" in capsys.readouterr().out
    assert "source bcb_sgs FAILED" in caplog.text


def test_run_sgs_end_is_brazil_date(monkeypatch):
    from datetime import date

    ends = []
    monkeypatch.setattr(run_all.time, "sleep", lambda s: None)
    monkeypatch.setattr(run_all, "today_br", lambda: date(2026, 11, 26))
    monkeypatch.setattr(bcb_sgs, "ensure_table", lambda con: None)
    monkeypatch.setattr(bcb_sgs, "ingest_series", lambda con, s, code, start, end: ends.append(end))
    run_all.run_sgs(None)
    assert set(ends) == {date(2026, 11, 26)}
