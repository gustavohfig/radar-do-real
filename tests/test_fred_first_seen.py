"""Unit tests for ingestion.fred_first_seen (no network: synthetic bronze JSON files in a temp folder)."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import duckdb
import pytest

from ingestion import bronze_upsert
from ingestion import fred_first_seen as ffs


def write_file(folder: Path, series_id: str, ingested_at: str, observations: list[tuple[str, str | None]],
               name: str | None = None) -> Path:
    """One bronze FRED file like ingestion/fred.py writes (metadata + raw response)."""
    path = folder / f"series={series_id}" / (name or f"{ingested_at.replace(':', '').replace('-', '')}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    obs = [{"realtime_start": "2026-11-26", "realtime_end": "2026-11-26", "date": d, "value": v}
           for d, v in observations]
    path.write_text(json.dumps({"metadata": {"source": "fred", "series_id": series_id,
                                             "ingested_at_utc": ingested_at},
                                "response": {"count": len(obs), "observations": obs}}), encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    folder = tmp_path / "data" / "bronze" / "fred"
    folder.mkdir(parents=True)
    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    yield con, folder
    con.close()


def table(con) -> dict[tuple[str, date], tuple[datetime, str]]:
    return {(s, d): (t, f) for s, d, t, f in con.execute(
        f"select series_id, obs_date, first_seen_at, source_file from {ffs.TABLE}").fetchall()}


def test_missing_values_do_not_count(env):
    con, folder = env
    write_file(folder, "DGS10", "2026-11-27T02:00:00+00:00",
               [("2026-11-24", "4.1"), ("2026-11-25", "."), ("2026-11-26", None)])
    assert ffs.run(con, folder) == (1, 1)
    assert list(table(con)) == [("DGS10", date(2026, 11, 24))]


def test_value_after_a_dot_is_first_seen_when_the_value_appears(env):
    """'.' on day 1 means nothing was published; the value downloaded on day 2 dates the sighting."""
    con, folder = env
    write_file(folder, "DFF", "2026-11-26T02:00:00+00:00", [("2026-11-25", ".")])
    write_file(folder, "DFF", "2026-11-27T02:00:00+00:00", [("2026-11-25", "3.88")])
    ffs.run(con, folder)
    assert table(con)[("DFF", date(2026, 11, 25))][0] == datetime(2026, 11, 27, 2, 0)


def test_earliest_download_wins_regardless_of_file_order(env):
    con, folder = env
    # file names sort the "wrong" way on purpose: the timestamp in the metadata decides
    write_file(folder, "VIXCLS", "2026-11-27T02:00:00+00:00", [("2026-11-24", "26.36")], name="a.json")
    write_file(folder, "VIXCLS", "2026-11-25T23:00:00+00:00", [("2026-11-24", "26.36")], name="b.json")
    ffs.run(con, folder)
    seen, src = table(con)[("VIXCLS", date(2026, 11, 24))]
    assert seen == datetime(2026, 11, 25, 23, 0)
    assert src == "data/bronze/fred/series=VIXCLS/b.json"


def test_timestamps_are_naive_utc(env):
    con, folder = env
    write_file(folder, "DGS2", "2026-11-27T02:34:25.468202+00:00", [("2026-11-24", "3.5")])
    ffs.run(con, folder)
    assert table(con)[("DGS2", date(2026, 11, 24))][0] == datetime(2026, 11, 27, 2, 34, 25, 468202)


def test_insert_only_the_date_never_moves_forward(env):
    """A later download of the same observation (or a revised value) never changes first_seen_at."""
    con, folder = env
    write_file(folder, "DGS10", "2026-11-27T02:00:00+00:00", [("2026-11-24", "4.1")])
    assert ffs.run(con, folder) == (1, 1)
    before = table(con)
    write_file(folder, "DGS10", "2026-11-28T02:00:00+00:00", [("2026-11-24", "4.2"), ("2026-11-25", "4.0")])
    assert ffs.run(con, folder) == (2, 1)
    after = table(con)
    assert after[("DGS10", date(2026, 11, 24))] == before[("DGS10", date(2026, 11, 24))]
    assert after[("DGS10", date(2026, 11, 25))][0] == datetime(2026, 11, 28, 2, 0)


def test_rows_survive_when_the_json_folder_is_gone(env, tmp_path):
    """CI without persisted JSON: the table keeps what it had; an empty scan inserts nothing."""
    con, folder = env
    write_file(folder, "DFF", "2026-11-27T02:00:00+00:00", [("2026-11-24", "3.88")])
    ffs.run(con, folder)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ffs.run(con, empty) == (0, 0)
    assert len(table(con)) == 1


def test_rerun_is_idempotent(env):
    con, folder = env
    write_file(folder, "DFF", "2026-11-27T02:00:00+00:00", [("2026-11-23", "3.88"), ("2026-11-24", "3.88")])
    first = ffs.run(con, folder)
    snapshot = table(con)
    assert ffs.run(con, folder) == (first[0], 0)
    assert table(con) == snapshot


def test_series_are_kept_apart(env):
    con, folder = env
    write_file(folder, "DGS10", "2026-11-27T02:00:00+00:00", [("2026-11-24", "4.1")])
    write_file(folder, "DGS2", "2026-11-26T02:00:00+00:00", [("2026-11-24", "3.5")])
    ffs.run(con, folder)
    t = table(con)
    assert t[("DGS10", date(2026, 11, 24))][0] == datetime(2026, 11, 27, 2, 0)
    assert t[("DGS2", date(2026, 11, 24))][0] == datetime(2026, 11, 26, 2, 0)


def test_to_naive_utc_converts_aware_timestamps():
    from datetime import timedelta, timezone
    brt = timezone(timedelta(hours=-3))
    assert ffs.to_naive_utc(datetime(2026, 11, 26, 23, 34, tzinfo=brt)) == datetime(2026, 11, 27, 2, 34)
    assert ffs.to_naive_utc(datetime(2026, 11, 27, 2, 34, tzinfo=timezone.utc)) == datetime(2026, 11, 27, 2, 34)
    assert ffs.to_naive_utc(datetime(2026, 11, 27, 2, 34)) == datetime(2026, 11, 27, 2, 34)  # naive = UTC


def test_non_utc_offset_in_metadata_is_converted(env):
    con, folder = env
    write_file(folder, "DFF", "2026-11-26T23:34:00-03:00", [("2026-11-24", "3.88")])
    ffs.run(con, folder)
    assert table(con)[("DFF", date(2026, 11, 24))][0] == datetime(2026, 11, 27, 2, 34)
