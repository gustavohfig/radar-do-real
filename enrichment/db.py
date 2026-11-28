"""Short DuckDB connections with retry while another process holds the file lock."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import duckdb

logger = logging.getLogger("enrichment.db")

LOCK_RETRIES = 20
LOCK_WAIT_S = 10.0


def _is_lock_error(exc: Exception) -> bool:
    text = str(exc).lower()
    # Windows reports the sharing violation in the OS language (e.g. "já está sendo usado por outro processo")
    return any(k in text for k in ("lock", "being used by another process", "already open",
                                   "sendo usado por outro processo"))


@contextmanager
def duckdb_connect(db_path: Path, read_only: bool = False, retries: int = LOCK_RETRIES,
                   wait_s: float = LOCK_WAIT_S,
                   sleep: Callable[[float], None] = time.sleep) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open `db_path` (read-only when possible), retrying on lock conflicts; always closes."""
    if read_only and not db_path.exists():
        raise FileNotFoundError(f"DuckDB file not found: {db_path}")
    if not read_only:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            con = duckdb.connect(str(db_path), read_only=read_only)
            break
        except (duckdb.IOException, duckdb.ConnectionException) as exc:
            if not _is_lock_error(exc) or attempt == retries:
                raise
            logger.warning("DuckDB is locked by another process, retry %d/%d in %.0fs", attempt, retries, wait_s)
            sleep(wait_s)
    try:
        yield con
    finally:
        con.close()


def table_exists(con: duckdb.DuckDBPyConnection, qualified: str) -> bool:
    """True if `schema.table` exists in the open database."""
    schema, table = qualified.split(".", 1)
    (n,) = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
        [schema, table]).fetchall()[0]
    return n > 0
