"""First time OUR pipeline saw each FRED observation (independent audit of the ALFRED release dates).

Why: silver.fred dates every FRED value by its ALFRED first release. That date is FRED's own metadata and has
known flaws (e.g. VIX "released" before a US holiday observation). The bronze JSON files are an independent
record: each one is a FRED response with its download time (metadata.ingested_at_utc). An observation with a
non-missing value that appears in a file downloaded at time t was certainly public at t. We keep, per
observation, the EARLIEST such t: bronze.fred_first_seen.first_seen_at is an upper bound of the real release.

* Source: data/bronze/fred/series=<id>/*.json (written by ingestion/fred.py; orphan files count too: the value
  was downloaded, so it was public). Rows with value "." are ignored (nothing was published).
* Insert-only (INSERT ... ON CONFLICT DO NOTHING), like bronze.fred_first_release: a later file can never move
  first_seen_at forward. Scanning the whole folder every run is cheap (tens of files) and idempotent; if the
  JSON folder is not persisted between CI runs, the rows already in the table are kept and only the new
  files add observations.
* first_seen_at only says something about the publication time when the download happened shortly after the
  observation. The initial backfill (26/11/2026) saw decades of history at once, so dbt only uses/audits rows
  with obs_date >= var first_seen_audit_start ("daqui para frente"); older ones are just recorded. For those
  rows silver.fred floors available_date at the first BR business day after the BRT date of first_seen_at.
* CI mode (GitHub Actions): data/bronze is NOT persisted, so the folder holds only the files downloaded that
  day (a missing folder = nothing to scan). That is enough: only new downloads can bring new observations, and
  the history stays in the table (insert-only).

Usage:
    python -m ingestion.fred_first_seen          # scan data/bronze/fred and insert new observations
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from ingestion.bronze_upsert import relative_source, run_in_transaction
from ingestion.common import BRONZE_DIR, DEFAULT_DB_PATH, connect_db, setup_logging
from ingestion.fred import MISSING

logger = logging.getLogger("ingestion.fred_first_seen")

FRED_BRONZE_DIR = BRONZE_DIR / "fred"
TABLE = "bronze.fred_first_seen"
KEY_COLS = ["series_id", "obs_date"]
COLUMNS = KEY_COLS + ["first_seen_at", "source_file"]
DDL = f"""
CREATE SCHEMA IF NOT EXISTS bronze;
CREATE TABLE IF NOT EXISTS {TABLE} (
    series_id      VARCHAR   NOT NULL,
    obs_date       DATE      NOT NULL,
    first_seen_at  TIMESTAMP NOT NULL,   -- UTC download time of the first bronze file with a value for it
    source_file    VARCHAR   NOT NULL,   -- that file (relative to the project root)
    PRIMARY KEY (series_id, obs_date)
);
"""


def ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create schema/table if missing."""
    con.execute(DDL)


def to_naive_utc(ts: datetime) -> datetime:
    """Naive UTC: an aware timestamp is converted to UTC first; a naive one is taken as UTC."""
    return ts if ts.tzinfo is None else ts.astimezone(timezone.utc).replace(tzinfo=None)


def read_file(path: Path) -> list[dict[str, object]]:
    """(series_id, obs_date, first_seen_at, source_file) for every non-missing value in one bronze file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = payload["metadata"]
    seen_at = to_naive_utc(datetime.fromisoformat(meta["ingested_at_utc"]))
    src = relative_source(path)
    return [
        {"series_id": meta["series_id"], "obs_date": date.fromisoformat(o["date"]),
         "first_seen_at": seen_at, "source_file": src}
        for o in payload["response"]["observations"]
        if o.get("value") not in (None, MISSING)
    ]


def scan(folder: Path = FRED_BRONZE_DIR) -> pd.DataFrame:
    """Earliest sighting of each observation across all bronze FRED files."""
    rows: list[dict[str, object]] = []
    for path in sorted(folder.glob("series=*/*.json")):
        rows.extend(read_file(path))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    if frame.empty:
        return frame
    return (frame.sort_values(["series_id", "obs_date", "first_seen_at", "source_file"])
                 .drop_duplicates(KEY_COLS, keep="first")
                 .reset_index(drop=True))


def insert_new(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Insert observations not in the table yet; returns how many were inserted."""
    if frame.empty:
        return 0

    def _insert() -> int:
        before = con.execute(f"SELECT count(*) FROM {TABLE}").fetchall()[0][0]
        con.register("incoming_first_seen", frame)
        try:
            con.execute(f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) SELECT {', '.join(COLUMNS)} "
                        f"FROM incoming_first_seen ON CONFLICT ({', '.join(KEY_COLS)}) DO NOTHING")
        finally:
            con.unregister("incoming_first_seen")
        return con.execute(f"SELECT count(*) FROM {TABLE}").fetchall()[0][0] - before

    return run_in_transaction(con, _insert)


def run(con: duckdb.DuckDBPyConnection, folder: Path = FRED_BRONZE_DIR) -> tuple[int, int]:
    """Scan the folder and insert new sightings; returns (observations scanned, inserted)."""
    ensure_table(con)
    frame = scan(folder)
    inserted = insert_new(con, frame)
    logger.info("fred_first_seen: %d observations in bronze files, %d new", len(frame), inserted)
    return len(frame), inserted


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Record the first time each FRED observation was downloaded.")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    setup_logging(args.log_level)
    with connect_db(args.db) as con:
        scanned, inserted = run(con)
    print(f"scanned={scanned} inserted={inserted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
