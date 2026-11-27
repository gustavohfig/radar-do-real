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
