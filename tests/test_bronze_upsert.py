"""Unit tests for ingestion.bronze_upsert (no network; in-memory DuckDB)."""

from __future__ import annotations

from datetime import date, datetime, timezone

import duckdb
import pandas as pd
import pytest

from ingestion import bronze_upsert
from ingestion.bronze_upsert import UpsertCounts, relative_source, stamp_frame, upsert_frame
from ingestion.common import PROJECT_ROOT

TABLE = "bronze.t"
KEY = ["k", "d"]
COLS = ["k", "d", "value", "raw", "source_file", "loaded_at"]
T1 = datetime(2026, 11, 26, 10, 0)
T2 = datetime(2026, 11, 27, 10, 0)


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute(
        """
        CREATE SCHEMA bronze;
        CREATE TABLE bronze.t (
            k VARCHAR NOT NULL, d DATE NOT NULL, value DOUBLE, raw VARCHAR,
            source_file VARCHAR NOT NULL, loaded_at TIMESTAMP NOT NULL,
            PRIMARY KEY (k, d)
        );
        """
    )
    yield c
    c.close()


def frame(rows, source="f1.json", ts=T1) -> pd.DataFrame:
    """rows: (k, d, value, raw)."""
    f = pd.DataFrame(rows, columns=["k", "d", "value", "raw"])
    f["source_file"] = source
    f["loaded_at"] = ts
    return f[COLS]


def table_rows(con):
    return con.execute(f"SELECT k, d, value, raw, source_file, loaded_at FROM {TABLE} ORDER BY k, d").fetchall()


ROWS = [("A", date(2026, 1, 1), 1.0, "1.0"), ("A", date(2026, 1, 2), 2.0, "2.0"), ("B", date(2026, 1, 1), None, ".")]


def test_empty_frame_is_noop(con):
    assert upsert_frame(con, TABLE, frame([]), KEY, "raw") == UpsertCounts()
    assert table_rows(con) == []


def test_insert_then_identical_is_unchanged_and_lineage_kept(con):
    assert upsert_frame(con, TABLE, frame(ROWS), KEY, "raw") == UpsertCounts(3, 0, 0)
    before = table_rows(con)
    assert upsert_frame(con, TABLE, frame(ROWS, "f2.json", T2), KEY, "raw") == UpsertCounts(0, 0, 3)
    assert table_rows(con) == before  # source_file/loaded_at did not move
    assert con.execute(f"SELECT count(*) FROM {TABLE}").fetchall() == [(3,)]


def test_changed_raw_updates_value_and_lineage(con):
    upsert_frame(con, TABLE, frame(ROWS), KEY, "raw")
    changed = [ROWS[0], ("A", date(2026, 1, 2), 2.5, "2.5"), ROWS[2], ("C", date(2026, 1, 1), 9.0, "9.0")]
    assert upsert_frame(con, TABLE, frame(changed, "f2.json", T2), KEY, "raw") == UpsertCounts(1, 1, 2)
    got = {(r[0], r[1]): r for r in table_rows(con)}
    assert got[("A", date(2026, 1, 2))][2:] == (2.5, "2.5", "f2.json", T2)
    assert got[("A", date(2026, 1, 1))][4:] == ("f1.json", T1)  # untouched row keeps old lineage
    assert got[("C", date(2026, 1, 1))][4:] == ("f2.json", T2)


def test_value_change_with_same_raw_is_ignored(con):
    """Change detection is on the raw payload only (by design)."""
    upsert_frame(con, TABLE, frame(ROWS), KEY, "raw")
    same_raw = [("A", date(2026, 1, 1), 999.0, "1.0")]
    assert upsert_frame(con, TABLE, frame(same_raw, "f2.json", T2), KEY, "raw") == UpsertCounts(0, 0, 1)
    assert table_rows(con)[0][2] == 1.0


@pytest.mark.parametrize(
    "old, new, expected_updated",
    [(None, None, 0), (None, "x", 1), ("x", None, 1), ("x", "x", 0)],
)
def test_null_change_col_uses_is_distinct_from(con, old, new, expected_updated):
    upsert_frame(con, TABLE, frame([("A", date(2026, 1, 1), 1.0, old)]), KEY, "raw")
    counts = upsert_frame(con, TABLE, frame([("A", date(2026, 1, 1), 1.0, new)], "f2.json", T2), KEY, "raw")
    assert counts == UpsertCounts(0, expected_updated, 1 - expected_updated)
    [(raw, src)] = con.execute(f"SELECT raw, source_file FROM {TABLE}").fetchall()
    assert raw == new
    assert src == ("f2.json" if expected_updated else "f1.json")


def test_failure_midway_rolls_back_and_leaves_table_intact(con):
    upsert_frame(con, TABLE, frame(ROWS), KEY, "raw")
    before = table_rows(con)
    bad = frame([("Z", date(2026, 1, 1), 1.0, "1"), ("A", date(2026, 1, 1), 5.0, "5")], "f2.json", T2)
    bad.loc[1, "source_file"] = None  # NOT NULL violation on the second row (an update)
    with pytest.raises(duckdb.Error):
        upsert_frame(con, TABLE, bad, KEY, "raw")
    assert table_rows(con) == before  # neither the insert of Z nor the update of A survived
    # no transaction left open, temporary view gone, the connection is reusable
    con.execute("BEGIN TRANSACTION")
    con.execute("ROLLBACK")
    with pytest.raises(duckdb.CatalogException):
        con.execute("SELECT * FROM incoming")
    assert upsert_frame(con, TABLE, frame([("Z", date(2026, 1, 1), 1.0, "1")]), KEY, "raw") == UpsertCounts(1, 0, 0)


@pytest.mark.xfail(strict=True, reason="reviewer finding: DuckDB 2.0.1 silently keeps the FIRST duplicate "
                   "and counts both as inserted; upsert_frame does not enforce its dedup precondition")
def test_duplicate_keys_in_frame_fail_without_partial_write(con):
    """Precondition: frame deduplicated on the key. If violated, it should fail loudly."""
    dup = frame([("A", date(2026, 1, 1), 1.0, "1"), ("A", date(2026, 1, 1), 2.0, "2")])
    with pytest.raises(duckdb.Error):
        upsert_frame(con, TABLE, dup, KEY, "raw")
    assert table_rows(con) == []


def test_works_after_unconsumed_fetchone(con):
    """DuckDB 2.x regression: register() after a pending fetchone() result."""
    con.execute(f"SELECT max(d) FROM {TABLE}").fetchone()
    assert upsert_frame(con, TABLE, frame(ROWS), KEY, "raw") == UpsertCounts(3, 0, 0)


def test_counts_add():
    assert UpsertCounts(1, 2, 3) + UpsertCounts(10, 20, 30) == UpsertCounts(11, 22, 33)


def test_stamp_frame_adds_lineage_naive_utc():
    path = PROJECT_ROOT / "data" / "bronze" / "x" / "f.json"
    f = stamp_frame(pd.DataFrame({"a": [1]}), path, datetime(2026, 11, 27, 1, 0, tzinfo=timezone.utc))
    assert f.loc[0, "source_file"] == "data/bronze/x/f.json"
    assert f.loc[0, "loaded_at"] == pd.Timestamp("2026-11-27 01:00")
    assert relative_source(path) == "data/bronze/x/f.json"
    assert bronze_upsert.PROJECT_ROOT == PROJECT_ROOT
