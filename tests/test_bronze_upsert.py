"""Unit tests for ingestion.bronze_upsert (no network; in-memory DuckDB)."""

from __future__ import annotations

from datetime import date, datetime, timezone

import duckdb
import pandas as pd
import pytest

from ingestion import bronze_upsert
from ingestion.bronze_upsert import (
    DuplicateKeyError,
    UpsertCounts,
    check_unique_keys,
    relative_source,
    run_in_transaction,
    stamp_frame,
    upsert_frame,
    upsert_rows,
)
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


def test_duplicate_keys_in_frame_fail_without_partial_write(con):
    """Precondition: frame deduplicated on the key. If violated, it fails loudly before writing."""
    dup = frame([("A", date(2026, 1, 1), 1.0, "1"), ("A", date(2026, 1, 1), 2.0, "2")])
    with pytest.raises(DuplicateKeyError, match=r"1 duplicate key\(s\)"):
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


# ---- Phase 3 review fixes: duplicates, transactions, error masking -------------------

INSERT_A = f"INSERT INTO {TABLE} VALUES ('A', DATE '2026-01-01', 1, '1', 'f', TIMESTAMP '2026-01-01')"


class SpyConnection:
    """Wraps a DuckDB connection: records SQL and fails on statements starting with `fail_on`."""

    def __init__(self, con, fail_on: str | tuple[str, ...] | None = None, error: Exception | None = None,
                 errors: dict[str, Exception] | None = None) -> None:
        """`errors` maps a statement prefix to its own exception (e.g. distinct COMMIT vs ROLLBACK errors)."""
        self._con = con
        self.fail_on = fail_on
        self.error = error or duckdb.ConnectionException("connection lost")
        self.errors = errors or {}
        self.sql: list[str] = []

    def execute(self, sql, *args, **kwargs):
        self.sql.append(" ".join(sql.split()))
        for prefix, err in self.errors.items():
            if self.sql[-1].startswith(prefix):
                raise err
        if self.fail_on and self.sql[-1].startswith(self.fail_on):
            raise self.error
        return self._con.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._con, name)


def no_open_transaction(con) -> bool:
    try:
        con.execute("BEGIN TRANSACTION")
    except duckdb.TransactionException:
        return False
    con.execute("ROLLBACK")
    return True


def test_duplicate_key_error_is_value_error_and_duckdb_error():
    assert issubclass(DuplicateKeyError, ValueError)
    assert issubclass(DuplicateKeyError, duckdb.IntegrityError)
    assert issubclass(DuplicateKeyError, duckdb.Error)
    err = DuplicateKeyError("x")
    assert isinstance(err, ValueError) and isinstance(err, duckdb.Error)
    assert not isinstance(err, duckdb.ConstraintException)  # not mistaken for a DB constraint hit


def test_check_unique_keys_message_has_count_and_sample():
    f = frame([("A", date(2026, 1, 1), 1.0, "1")] * 3 + [("B", date(2026, 1, 1), 1.0, "1")])
    with pytest.raises(DuplicateKeyError) as exc:
        check_unique_keys(f, KEY)
    assert "2 duplicate key(s)" in str(exc.value) and "'k': 'A'" in str(exc.value)
    check_unique_keys(frame(ROWS), KEY)  # unique: no error
    check_unique_keys(frame([]), KEY)


def test_same_date_different_key_is_not_duplicate(con):
    f = frame([("A", date(2026, 1, 1), 1.0, "1"), ("B", date(2026, 1, 1), 2.0, "2")])
    assert upsert_frame(con, TABLE, f, KEY, "raw") == UpsertCounts(2, 0, 0)


def test_upsert_frame_duplicates_fail_before_begin(con):
    spy = SpyConnection(con)
    dup = frame([("A", date(2026, 1, 1), 1.0, "1"), ("A", date(2026, 1, 1), 2.0, "2")])
    with pytest.raises(DuplicateKeyError):
        upsert_frame(spy, TABLE, dup, KEY, "raw")
    assert spy.sql == []  # nothing sent to DuckDB, not even BEGIN


def test_upsert_rows_direct_with_duplicates_raises_and_writes_nothing(con):
    upsert_frame(con, TABLE, frame(ROWS), KEY, "raw")
    before = table_rows(con)
    dup = frame([("Z", date(2026, 1, 1), 1.0, "1"), ("Z", date(2026, 1, 1), 2.0, "2")], "f2.json", T2)
    with pytest.raises(DuplicateKeyError):
        upsert_rows(con, TABLE, dup, KEY, "raw")
    assert table_rows(con) == before
    with pytest.raises(duckdb.CatalogException):  # the check runs before register()
        con.execute("SELECT * FROM incoming")


def test_upsert_rows_has_no_transaction_of_its_own(con):
    """The caller owns the transaction: its ROLLBACK undoes what upsert_rows wrote."""
    spy = SpyConnection(con)
    spy.execute("BEGIN TRANSACTION")
    assert upsert_rows(spy, TABLE, frame(ROWS), KEY, "raw") == UpsertCounts(3, 0, 0)
    spy.execute("ROLLBACK")
    assert not any(s.startswith(("BEGIN", "COMMIT", "ROLLBACK")) for s in spy.sql[1:-1])
    assert table_rows(con) == []


def test_upsert_rows_counts_match_upsert_frame(con):
    upsert_rows(con, TABLE, frame(ROWS), KEY, "raw")
    changed = [ROWS[0], ("A", date(2026, 1, 2), 2.5, "2.5"), ("C", date(2026, 1, 1), 9.0, "9.0")]
    assert upsert_rows(con, TABLE, frame(changed, "f2.json", T2), KEY, "raw") == UpsertCounts(1, 1, 1)


def test_run_in_transaction_commits_and_returns_result(con):
    def fn():
        con.execute(INSERT_A)
        return 42

    assert run_in_transaction(con, fn) == 42
    assert len(table_rows(con)) == 1 and no_open_transaction(con)


def test_rollback_failure_logged_and_original_error_propagates(con, caplog):
    spy = SpyConnection(con, fail_on="ROLLBACK")

    def fn():
        spy.execute(INSERT_A)
        raise ValueError("original failure")

    with caplog.at_level("ERROR", logger="ingestion.bronze_upsert"):
        with pytest.raises(ValueError, match="original failure") as exc:
            run_in_transaction(spy, fn)
    assert not isinstance(exc.value, duckdb.ConnectionException)
    assert "ROLLBACK failed" in caplog.text
    assert "connection lost" in caplog.text  # the rollback error is in the logged traceback
    con.execute("ROLLBACK")  # the spy blocked it; clean up the real connection
    assert table_rows(con) == []


def test_drop_view_failure_does_not_mask_original_error(con, caplog):
    spy = SpyConnection(con, fail_on="DROP VIEW")
    bad = frame([("Z", date(2026, 1, 1), 1.0, "1")])
    bad.loc[0, "source_file"] = None  # NOT NULL violation inside the INSERT
    with caplog.at_level("WARNING", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.ConstraintException):
            upsert_frame(spy, TABLE, bad, KEY, "raw")
    assert "could not drop the temporary view 'incoming'" in caplog.text
    assert table_rows(con) == [] and no_open_transaction(con)


def test_drop_view_failure_after_success_still_commits(con, caplog):
    spy = SpyConnection(con, fail_on="DROP VIEW")
    with caplog.at_level("WARNING", logger="ingestion.bronze_upsert"):
        assert upsert_frame(spy, TABLE, frame(ROWS), KEY, "raw") == UpsertCounts(3, 0, 0)
    assert "could not drop" in caplog.text
    assert len(table_rows(con)) == 3 and no_open_transaction(con)


def test_keyboard_interrupt_rolls_back_and_is_reraised(con):
    def fn():
        con.execute(INSERT_A)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_in_transaction(con, fn)
    assert table_rows(con) == [] and no_open_transaction(con)


def test_keyboard_interrupt_with_failing_rollback_is_still_keyboard_interrupt(con, caplog):
    spy = SpyConnection(con, fail_on="ROLLBACK")

    def fn():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_in_transaction(spy, fn)
    assert "ROLLBACK failed" in caplog.text
    con.execute("ROLLBACK")


def test_relative_source_and_stamp_frame_follow_patched_project_root(monkeypatch, tmp_path):
    """Lineage always resolves against bronze_upsert.PROJECT_ROOT (the single patch point in tests)."""
    path = tmp_path / "data" / "bronze" / "x" / "f.json"
    with pytest.raises(ValueError):  # outside the real project root
        relative_source(path)
    monkeypatch.setattr(bronze_upsert, "PROJECT_ROOT", tmp_path)
    assert relative_source(path) == "data/bronze/x/f.json"
    f = stamp_frame(pd.DataFrame({"a": [1]}), path, T1)
    assert f.loc[0, "source_file"] == "data/bronze/x/f.json"


def test_root_kwarg_was_removed():
    with pytest.raises(TypeError):
        relative_source(PROJECT_ROOT / "f.json", PROJECT_ROOT)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        stamp_frame(pd.DataFrame({"a": [1]}), PROJECT_ROOT / "f.json", T1, root=PROJECT_ROOT)  # type: ignore[call-arg]


# ---- Phase 3.1 review fixes: COMMIT errors, single uniqueness check ------------------

def test_commit_error_propagates_and_failed_rollback_is_debug_only(con, caplog):
    """COMMIT fails, then the best-effort ROLLBACK fails too: original error up, ROLLBACK noise at DEBUG."""
    spy = SpyConnection(con, fail_on=("COMMIT", "ROLLBACK"), error=duckdb.TransactionException("commit boom"))

    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.TransactionException, match="commit boom"):
            run_in_transaction(spy, lambda: spy.execute(INSERT_A))
    assert [s.split()[0] for s in spy.sql] == ["BEGIN", "INSERT", "COMMIT", "ROLLBACK"]
    records = [r for r in caplog.records if r.name == "ingestion.bronze_upsert"]
    assert [r.levelname for r in records] == ["DEBUG"]
    assert "ROLLBACK after failed COMMIT" in records[0].getMessage()
    assert records[0].exc_info is not None  # the rollback error stays inspectable at DEBUG
    assert not any(r.levelno >= 30 for r in records)  # nothing at WARNING/ERROR
    assert "ROLLBACK failed" not in caplog.text
    con.execute("ROLLBACK")  # the spy blocked both; clean up the real connection
    assert table_rows(con) == []


def test_commit_error_with_working_rollback_logs_nothing(con, caplog):
    spy = SpyConnection(con, fail_on="COMMIT", error=duckdb.TransactionException("commit boom"))
    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.TransactionException, match="commit boom"):
            run_in_transaction(spy, lambda: spy.execute(INSERT_A))
    assert spy.sql[-1] == "ROLLBACK"  # rollback attempted and reached DuckDB
    assert caplog.records == []
    assert table_rows(con) == [] and no_open_transaction(con)


def test_real_duckdb_commit_conflict_propagates_without_error_log(con, caplog):
    """Real DuckDB: a commit-time PK conflict ends the transaction; the follow-up ROLLBACK is DEBUG noise."""
    writer, other = con.cursor(), con.cursor()
    other.execute("BEGIN TRANSACTION")
    other.execute(INSERT_A)

    def fn():
        writer.execute(INSERT_A.replace("1, '1'", "2, '2'"))  # same key ('A', 2026-01-01)
        other.execute("COMMIT")  # the other transaction wins the key first

    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.TransactionException, match="Failed to commit"):
            run_in_transaction(writer, fn)
    levels = [r.levelname for r in caplog.records if r.name == "ingestion.bronze_upsert"]
    assert levels == ["DEBUG"]
    assert "ROLLBACK failed" not in caplog.text
    assert con.execute(f"SELECT value FROM {TABLE}").fetchall() == [(1.0,)]
    assert no_open_transaction(writer)


def test_fn_error_with_failed_rollback_still_logs_at_error(con, caplog):
    """Regression guard: the DEBUG downgrade applies only to COMMIT errors."""
    spy = SpyConnection(con, fail_on="ROLLBACK")

    def fn():
        raise ValueError("fn boom")

    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(ValueError, match="fn boom"):
            run_in_transaction(spy, fn)
    assert [r.levelname for r in caplog.records] == ["ERROR"]
    assert "COMMIT" not in [s.split()[0] for s in spy.sql]  # COMMIT never attempted after fn failed
    con.execute("ROLLBACK")


@pytest.fixture
def check_spy(monkeypatch):
    calls: list[tuple[int, list[str]]] = []
    real = bronze_upsert.check_unique_keys

    def spy(frame_, key_cols):
        calls.append((len(frame_), list(key_cols)))
        return real(frame_, key_cols)

    monkeypatch.setattr(bronze_upsert, "check_unique_keys", spy)
    return calls


def test_upsert_frame_checks_unique_keys_exactly_once(con, check_spy):
    assert upsert_frame(con, TABLE, frame(ROWS), KEY, "raw") == UpsertCounts(3, 0, 0)
    assert check_spy == [(3, KEY)]


def test_upsert_rows_direct_checks_unique_keys_exactly_once(con, check_spy):
    assert upsert_rows(con, TABLE, frame(ROWS), KEY, "raw") == UpsertCounts(3, 0, 0)
    assert check_spy == [(3, KEY)]


def test_empty_frame_skips_unique_check(con, check_spy):
    upsert_frame(con, TABLE, frame([]), KEY, "raw")
    upsert_rows(con, TABLE, frame([]), KEY, "raw")
    assert check_spy == []


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([("A", date(2026, 1, 1), 1.0, "1")] * 2, 1),
        ([("A", date(2026, 1, 1), 1.0, "1")] * 4, 3),
        ([("A", date(2026, 1, 1), 1.0, "1")] * 2 + [("B", date(2026, 1, 1), 1.0, "1")] * 3, 3),
        ([("A", date(2026, 1, 1), 1.0, "1"), ("A", date(2026, 1, 1), 2.0, "2"), ("A", date(2026, 1, 2), 3.0, "3")], 1),
    ],
)
def test_duplicate_count_is_repeats_beyond_first(rows, expected):
    with pytest.raises(DuplicateKeyError, match=rf"frame has {expected} duplicate key\(s\) on \['k', 'd'\]"):
        check_unique_keys(frame(rows), KEY)


def test_duplicate_sample_lists_repeats_only_and_caps_at_three():
    rows = [("A", date(2026, 1, 1), 1.0, "1")] * 2 + [("B", date(2026, 1, 1), 1.0, "1")] * 4
    with pytest.raises(DuplicateKeyError) as exc:
        check_unique_keys(frame(rows), KEY)
    msg = str(exc.value)
    assert "frame has 4 duplicate key(s)" in msg
    assert msg.count("{'k': ") == 3  # head(3) of the repeats


# ---- Phase 3.2 review: _rollback narrows the DEBUG downgrade to TransactionException ---

def test_commit_error_with_non_transaction_rollback_error_logs_at_error(con, caplog):
    """COMMIT fails, then ROLLBACK fails with something OTHER than TransactionException: ERROR + traceback."""
    commit_err = duckdb.TransactionException("commit boom")
    spy = SpyConnection(con, errors={"COMMIT": commit_err, "ROLLBACK": duckdb.ConnectionException("conn gone")})

    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.TransactionException, match="commit boom") as exc:
            run_in_transaction(spy, lambda: spy.execute(INSERT_A))
    assert exc.value is commit_err  # the original COMMIT error, not the ROLLBACK one
    assert [s.split()[0] for s in spy.sql] == ["BEGIN", "INSERT", "COMMIT", "ROLLBACK"]
    records = [r for r in caplog.records if r.name == "ingestion.bronze_upsert"]
    assert [r.levelname for r in records] == ["ERROR"]
    assert "ROLLBACK failed" in records[0].getMessage()
    assert records[0].exc_info is not None and records[0].exc_info[0] is duckdb.ConnectionException
    assert "conn gone" in caplog.text
    con.execute("ROLLBACK")  # the spy blocked it; clean up the real connection
    assert table_rows(con) == []


def test_commit_error_with_runtime_error_on_rollback_logs_at_error(con, caplog):
    """Not even a duckdb.Error: still ERROR, original COMMIT error still propagates."""
    spy = SpyConnection(con, errors={"COMMIT": duckdb.TransactionException("commit boom"),
                                     "ROLLBACK": RuntimeError("weird")})
    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.TransactionException, match="commit boom"):
            run_in_transaction(spy, lambda: spy.execute(INSERT_A))
    records = [r for r in caplog.records if r.name == "ingestion.bronze_upsert"]
    assert [r.levelname for r in records] == ["ERROR"]
    assert records[0].exc_info[0] is RuntimeError
    con.execute("ROLLBACK")


def test_commit_error_with_transaction_exception_on_rollback_is_debug_with_new_message(con, caplog):
    """Distinct COMMIT/ROLLBACK errors: only the expected TransactionException on ROLLBACK is downgraded."""
    commit_err = duckdb.ConstraintException("commit boom")  # COMMIT error type is irrelevant
    rollback_err = duckdb.TransactionException("no transaction is active")
    spy = SpyConnection(con, errors={"COMMIT": commit_err, "ROLLBACK": rollback_err})

    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(duckdb.ConstraintException) as exc:
            run_in_transaction(spy, lambda: spy.execute(INSERT_A))
    assert exc.value is commit_err
    records = [r for r in caplog.records if r.name == "ingestion.bronze_upsert"]
    assert [r.levelname for r in records] == ["DEBUG"]
    assert records[0].getMessage() == (
        "ROLLBACK after failed COMMIT failed (expected: transaction already ended)"
    )
    assert records[0].exc_info[1] is rollback_err
    assert "ROLLBACK failed;" not in caplog.text
    con.execute("ROLLBACK")
    assert table_rows(con) == []


def test_fn_error_with_transaction_exception_on_rollback_still_logs_at_error(con, caplog):
    """TransactionException on ROLLBACK is only expected after a failed COMMIT, not after fn() fails."""
    spy = SpyConnection(con, errors={"ROLLBACK": duckdb.TransactionException("rb boom")})

    def fn():
        raise ValueError("fn boom")

    with caplog.at_level("DEBUG", logger="ingestion.bronze_upsert"):
        with pytest.raises(ValueError, match="fn boom"):
            run_in_transaction(spy, fn)
    records = [r for r in caplog.records if r.name == "ingestion.bronze_upsert"]
    assert [r.levelname for r in records] == ["ERROR"]
    assert "ROLLBACK failed" in records[0].getMessage()
    con.execute("ROLLBACK")
