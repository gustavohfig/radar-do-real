"""Generic idempotent upsert into bronze tables, shared by bcb_focus, fred and yahoo.

bcb_sgs.py has its own SGS-specific upsert; this module generalizes the same pattern
(natural-key PRIMARY KEY + ON CONFLICT DO UPDATE only when the raw payload changed) so it
can later move to common.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from ingestion.common import PROJECT_ROOT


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
    """Add the lineage columns source_file and loaded_at (naive UTC)."""
    frame = frame.copy()
    frame["source_file"] = relative_source(path)
    frame["loaded_at"] = run_ts.replace(tzinfo=None)
    return frame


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
    `frame` must already be deduplicated on `key_cols` and have exactly the table's columns.
    """
    if frame.empty:
        return UpsertCounts()
    cols = list(frame.columns)
    col_list = ", ".join(cols)
    join = " AND ".join(f"t.{c} = i.{c}" for c in key_cols)
    first_key = key_cols[0]
    set_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in key_cols)
    # DuckDB 2.x refuses register() while a previous execute() result is still unfetched
    # (e.g. after a fetchone()); a new execute() closes it, so BEGIN goes first.
    con.execute("BEGIN TRANSACTION")
    try:
        con.register("incoming", frame)
        inserted, updated = con.execute(
            f"""
            SELECT count(*) FILTER (WHERE t.{first_key} IS NULL),
                   count(*) FILTER (WHERE t.{first_key} IS NOT NULL
                                    AND t.{change_col} IS DISTINCT FROM i.{change_col})
            FROM incoming i LEFT JOIN {table} t ON {join}
            """
        ).fetchone()
        con.execute(
            f"""
            INSERT INTO {table} ({col_list}) SELECT {col_list} FROM incoming
            ON CONFLICT ({", ".join(key_cols)}) DO UPDATE SET {set_clause}
            WHERE {change_col} IS DISTINCT FROM EXCLUDED.{change_col}
            """
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.execute("DROP VIEW IF EXISTS incoming")  # unregister() raises if never registered
    return UpsertCounts(inserted, updated, len(frame) - inserted - updated)
