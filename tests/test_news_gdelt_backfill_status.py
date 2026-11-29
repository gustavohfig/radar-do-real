"""Unit tests (no network) for news_gdelt.backfill_floor / backfill_status / --check-backfill."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import duckdb
import pytest

from ingestion import news_gdelt as g
from ingestion.news_common import LOG_TABLE

Q1, Q2 = list(g.QUERIES)[:2]
SINCE = date(2024, 1, 1)


def _log(con: duckdb.DuckDBPyConnection, qid: str, start: str, end: str, truncated: bool = False,
         source: str = g.SOURCE) -> None:
    g.ensure_tables(con)
    con.execute(f"INSERT INTO {LOG_TABLE} VALUES (?, ?, CAST(? AS TIMESTAMP), CAST(? AS TIMESTAMP), "
                "now()::TIMESTAMP, 'q', 200, ?, ?, 'f.json')",
                [source, qid, start, end, 250 if truncated else 10, truncated])


@pytest.fixture()
def con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect(":memory:")
    c.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    yield c
    c.close()


def _complete(con: duckdb.DuckDBPyConnection, qid: str, oldest: str = "2024-01-01 00:00:00") -> None:
    _log(con, qid, oldest, "2025-06-01 00:00:00")
    _log(con, qid, "2025-06-01 00:00:00", "2026-11-28 00:00:00")


def test_floor_is_since_or_index_start() -> None:
    assert g.backfill_floor(SINCE) == datetime(2024, 1, 1)
    assert g.backfill_floor(date(2010, 5, 5)) == datetime(2017, 1, 1)
    assert g.backfill_floor(date(2017, 1, 1)) == datetime(2017, 1, 1)
    assert g.backfill_floor(SINCE).tzinfo is None  # compared with naive TIMESTAMP columns


def test_empty_log_is_not_done(con) -> None:
    status = g.backfill_status(con, SINCE, [Q1])
    assert status == {Q1: (None, 0, False)}


def test_done_exactly_at_floor_and_below(con) -> None:
    _complete(con, Q1)
    _complete(con, Q2, oldest="2023-12-25 00:00:00")
    st = g.backfill_status(con, SINCE, [Q1, Q2])
    assert st[Q1] == (datetime(2024, 1, 1), 0, True)
    assert st[Q2][2] is True


def test_not_done_above_floor(con) -> None:
    _complete(con, Q1, oldest="2024-01-01 06:00:00")
    assert g.backfill_status(con, SINCE, [Q1])[Q1][2] is False


def test_truncated_hole_blocks_done(con) -> None:
    _log(con, Q1, "2024-01-01 00:00:00", "2024-02-01 00:00:00")
    _log(con, Q1, "2024-03-01 00:00:00", "2024-04-01 00:00:00", truncated=True)  # 01/02..01/03 never read
    lo, holes, done = g.backfill_status(con, SINCE, [Q1])[Q1]
    assert (lo, holes, done) == (datetime(2024, 1, 1), 1, False)


def test_contiguous_truncated_window_is_not_a_hole(con) -> None:
    _log(con, Q1, "2024-01-01 00:00:00", "2024-02-01 00:00:00")
    _log(con, Q1, "2024-02-01 00:00:00", "2024-03-01 00:00:00", truncated=True)  # covered start = prev end
    assert g.backfill_status(con, SINCE, [Q1])[Q1] == (datetime(2024, 1, 1), 0, True)


def test_index_floor_for_old_since(con) -> None:
    _complete(con, Q1, oldest="2017-01-01 00:00:00")
    assert g.backfill_status(con, date(2005, 1, 1), [Q1])[Q1][2] is True
    _complete(con, Q2, oldest="2017-01-02 00:00:00")
    assert g.backfill_status(con, date(2005, 1, 1), [Q2])[Q2][2] is False


def test_other_sources_and_queries_ignored(con) -> None:
    _log(con, Q1, "2010-01-01 00:00:00", "2026-11-28 00:00:00", source="google_rss")
    _complete(con, Q2)
    st = g.backfill_status(con, SINCE, [Q1, Q2])
    assert st[Q1] == (None, 0, False) and st[Q2][2] is True


def test_default_query_list_is_every_query(con) -> None:
    assert set(g.backfill_status(con, SINCE)) == set(g.QUERIES)


@pytest.mark.parametrize("oldest, expect_calls", [("2024-01-01 00:00:00", 0), ("2024-01-08 00:00:00", 1)])
def test_done_means_backfill_makes_no_request(con, monkeypatch, oldest: str, expect_calls: int) -> None:
    """backfill_status(...)=done must agree with _backfill: no window requested when done."""
    _complete(con, Q1, oldest=oldest)
    calls: list[tuple] = []

    def fake_window(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("no network in unit tests")

    monkeypatch.setattr(g, "ingest_window", fake_window)
    out = g._Outcome()
    g._backfill(g.conn_factory(con), object(), g._Throttle(0), [Q1], SINCE, g.Deadline(None), 168, [], out)
    assert len(calls) == expect_calls
    assert g.backfill_status(con, SINCE, [Q1])[Q1][2] is (expect_calls == 0)


def _cli(tmp_path: Path, monkeypatch, capsys, *extra: str) -> tuple[int, str]:
    def no_network(*a, **k):
        raise AssertionError("--check-backfill must not make requests")

    monkeypatch.setattr("requests.Session.get", no_network)
    rc = g.main(["--check-backfill", "--db", str(tmp_path / "radar.duckdb"), *extra])
    return rc, capsys.readouterr().out


def test_cli_check_backfill_false_then_true(tmp_path: Path, monkeypatch, capsys) -> None:
    db = tmp_path / "radar.duckdb"
    c = duckdb.connect(str(db))
    c.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    _complete(c, Q1)
    c.close()
    rc, out = _cli(tmp_path, monkeypatch, capsys, "--backfill-since", "2024-01-01", "--queries", Q1, Q2)
    lines = out.strip().splitlines()
    assert rc == 0 and lines[-1] == "backfill_done=false"
    assert f"backfill query={Q1} oldest_covered=2024-01-01 00:00:00 truncated_holes=0 done=true" in lines
    assert any(l.startswith(f"backfill query={Q2} oldest_covered=None") and l.endswith("done=false") for l in lines)
    # exactly one backfill_done= line (the workflow parses it with sed)
    assert sum(l.startswith("backfill_done=") for l in lines) == 1
    rc, out = _cli(tmp_path, monkeypatch, capsys, "--backfill-since", "2024-01-01", "--queries", Q1)
    assert rc == 0 and out.strip().splitlines()[-1] == "backfill_done=true"


def test_cli_check_backfill_requires_since(tmp_path: Path, monkeypatch, capsys) -> None:
    with pytest.raises(SystemExit):
        _cli(tmp_path, monkeypatch, capsys)
