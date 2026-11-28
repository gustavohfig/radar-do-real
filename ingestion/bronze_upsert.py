"""Generic idempotent upsert into bronze tables, shared by every bronze source.

Pattern: natural-key PRIMARY KEY + ON CONFLICT DO UPDATE only when the raw payload changed,
so a re-read of identical data leaves source_file/loaded_at untouched.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, TypeVar

import duckdb
import pandas as pd

from ingestion.common import PROJECT_ROOT

logger = logging.getLogger("ingestion.bronze_upsert")

T = TypeVar("T")


class DuplicateKeyError(duckdb.IntegrityError, ValueError):
    """The incoming frame repeats a natural key (caller forgot to deduplicate).

    A ValueError (bad argument) that is also a duckdb.IntegrityError, so callers catching
    either family see it. DuckDB itself would silently keep the first duplicate.
    """


@dataclass(frozen=True)
class UpsertCounts:
    """Outcome of one upsert: rows inserted, updated (raw changed) and unchanged."""

    inserted: int = 0
    updated: int = 0
    unchanged: int = 0

    def __add__(self, other: "UpsertCounts") -> "UpsertCounts":
        return UpsertCounts(self.inserted + other.inserted, self.updated + other.updated,
                            self.unchanged + other.unchanged)


def relative_source(path: Path) -> str:
    """Bronze file path relative to the project root, POSIX style (lineage column)."""
    return path.relative_to(PROJECT_ROOT).as_posix()


def stamp_frame(frame: pd.DataFrame, path: Path, run_ts: datetime) -> pd.DataFrame:
    """Add the lineage columns source_file (relative to the project root) and loaded_at (naive UTC)."""
    frame = frame.copy()
    frame["source_file"] = relative_source(path)
    frame["loaded_at"] = run_ts.replace(tzinfo=None)
    return frame


def check_unique_keys(frame: pd.DataFrame, key_cols: list[str]) -> None:
    """Raise DuplicateKeyError if `frame` repeats any `key_cols` combination."""
    dup = frame.duplicated(key_cols, keep="first")  # True for every repeat after the first
    if dup.any():
        sample = frame.loc[dup, key_cols].head(3).to_dict("records")
        raise DuplicateKeyError(
            f"frame has {int(dup.sum())} duplicate key(s) on {key_cols}; "
            f"deduplicate before upserting (e.g. {sample})"
        )


def run_in_transaction(con: duckdb.DuckDBPyConnection, fn: Callable[[], T]) -> T:
    """Run `fn` inside BEGIN/COMMIT; ROLLBACK on any error and re-raise the ORIGINAL error.

    If the ROLLBACK itself fails (e.g. broken connection), that failure is logged and the
    original exception still propagates (it would otherwise be masked). When the error comes
    from the COMMIT itself, DuckDB has normally already ended the transaction, so the
    best-effort ROLLBACK failing ("no transaction is active") is expected and logged at DEBUG.
    Only a `duckdb.TransactionException` after a failed COMMIT goes to DEBUG; any other ROLLBACK
    failure (or a TransactionException after an error in `fn`) is logged with its traceback.

    Known limit: a KeyboardInterrupt/SystemExit raised DURING the ROLLBACK is not caught
    (`_rollback` catches Exception only, on purpose: Ctrl+C must still stop the process), so it
    replaces the original exception, which is then only visible as its `__context__`.
    """
    # BEGIN first: as a fresh execute() it also closes any pending result, which DuckDB 2.x
    # requires before con.register() (ResourceInUseException otherwise).
    con.execute("BEGIN TRANSACTION")
    try:
        result = fn()
    except BaseException:
        _rollback(con, after_commit_error=False)
        raise
    try:
        con.execute("COMMIT")
    except BaseException:
        _rollback(con, after_commit_error=True)
        raise
    return result


def _rollback(con: duckdb.DuckDBPyConnection, *, after_commit_error: bool) -> None:
    """Best-effort ROLLBACK that never raises (the caller re-raises the original error)."""
    try:
        con.execute("ROLLBACK")
    except duckdb.TransactionException:
        # After a failed COMMIT DuckDB has already ended the transaction, so "no transaction
        # is active" is expected, not news. Any other ROLLBACK failure is still logged loudly.
        if after_commit_error:
            logger.debug("ROLLBACK after failed COMMIT failed (expected: transaction already ended)",
                         exc_info=True)
        else:
            logger.exception("ROLLBACK failed; re-raising the original error")
    except Exception:  # never mask the original error
        logger.exception("ROLLBACK failed; re-raising the original error")


def upsert_rows(
    con: duckdb.DuckDBPyConnection,
    table: str,
    frame: pd.DataFrame,
    key_cols: list[str],
    change_col: str,
) -> UpsertCounts:
    """Upsert core WITHOUT transaction handling (the caller owns BEGIN/COMMIT).

    Same semantics as upsert_frame; use upsert_frame unless you already are inside a
    transaction. Refuses duplicate keys before touching the database.
    """
    if frame.empty:
        return UpsertCounts()
    check_unique_keys(frame, key_cols)
    return _upsert_checked(con, table, frame, key_cols, change_col)


def _upsert_checked(
    con: duckdb.DuckDBPyConnection,
    table: str,
    frame: pd.DataFrame,
    key_cols: list[str],
    change_col: str,
) -> UpsertCounts:
    """upsert_rows body for a non-empty frame whose keys were already checked unique."""
    cols = list(frame.columns)
    col_list = ", ".join(cols)
    join = " AND ".join(f"t.{c} = i.{c}" for c in key_cols)
    first_key = key_cols[0]
    set_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in key_cols)
    con.register("incoming", frame)
    try:
        [(inserted, updated)] = con.execute(
            f"""
            SELECT count(*) FILTER (WHERE t.{first_key} IS NULL),
                   count(*) FILTER (WHERE t.{first_key} IS NOT NULL
                                    AND t.{change_col} IS DISTINCT FROM i.{change_col})
            FROM incoming i LEFT JOIN {table} t ON {join}
            """
        ).fetchall()
        con.execute(
            f"""
            INSERT INTO {table} ({col_list}) SELECT {col_list} FROM incoming
            ON CONFLICT ({", ".join(key_cols)}) DO UPDATE SET {set_clause}
            WHERE {change_col} IS DISTINCT FROM EXCLUDED.{change_col}
            """
        )
    finally:
        _drop_incoming(con)
    return UpsertCounts(inserted, updated, len(frame) - inserted - updated)


def _drop_incoming(con: duckdb.DuckDBPyConnection) -> None:
    """Drop the temporary 'incoming' view; a failure is logged, never raised over the real error."""
    try:
        con.execute("DROP VIEW IF EXISTS incoming")  # unregister() raises if never registered
    except Exception:
        logger.warning("could not drop the temporary view 'incoming'", exc_info=True)


def upsert_frame(
    con: duckdb.DuckDBPyConnection,
    table: str,
    frame: pd.DataFrame,
    key_cols: list[str],
    change_col: str,
) -> UpsertCounts:
    """Upsert `frame` into `table` in one transaction.

    Rows whose key is new are inserted; rows whose `change_col` (raw payload) differs are
    updated; identical rows are left untouched (their source_file/loaded_at do not move).
    `frame` must have exactly the table's columns and be deduplicated on `key_cols`: a
    repeated key raises DuplicateKeyError (a ValueError) before anything is written.
    """
    if frame.empty:
        return UpsertCounts()
    check_unique_keys(frame, key_cols)  # fail before BEGIN: no partial write possible
    return run_in_transaction(con, lambda: _upsert_checked(con, table, frame, key_cols, change_col))
