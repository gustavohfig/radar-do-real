"""Final labels in DuckDB: `enrichment.news_labels`, key (news_id, prompt_version), insert-only."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from enrichment.db import duckdb_connect
from enrichment.schema import NewsClassification

logger = logging.getLogger("enrichment.store")

LABELS_TABLE = "enrichment.news_labels"

DDL = f"""
CREATE SCHEMA IF NOT EXISTS enrichment;
CREATE TABLE IF NOT EXISTS {LABELS_TABLE} (
    news_id              VARCHAR   NOT NULL,  -- bronze.news.news_id
    prompt_version       VARCHAR   NOT NULL,  -- e.g. classify_v1
    relevance            DOUBLE    NOT NULL,  -- 0..1
    direction_brl        VARCHAR   NOT NULL,  -- fortalece_real | enfraquece_real | neutro
    confidence           DOUBLE    NOT NULL,  -- 0..1
    topic                VARCHAR   NOT NULL,
    horizon              VARCHAR,             -- curto | medio | longo | NULL
    rationale            VARCHAR   NOT NULL,  -- <= 200 chars
    numbers_grounded     BOOLEAN   NOT NULL,  -- every number in rationale appears in title/description
    provider             VARCHAR   NOT NULL,  -- gemini | ollama
    model                VARCHAR   NOT NULL,
    prompt_sha           VARCHAR   NOT NULL,  -- sha256(prompt file)[:12]
    text_hash            VARCHAR   NOT NULL,  -- sha256(normalized title + description)
    from_cache           BOOLEAN   NOT NULL,  -- label reused from the response cache
    labeled_at_utc       TIMESTAMP NOT NULL,
    is_market_recap      BOOLEAN,             -- prompt v2+: headline only reports the move (NULL in classify_v1)
    PRIMARY KEY (news_id, prompt_version)
);
ALTER TABLE {LABELS_TABLE} ADD COLUMN IF NOT EXISTS is_market_recap BOOLEAN;
"""

COLUMNS = ["news_id", "prompt_version", "relevance", "direction_brl", "confidence", "topic", "horizon",
           "rationale", "numbers_grounded", "provider", "model", "prompt_sha", "text_hash", "from_cache",
           "labeled_at_utc", "is_market_recap"]


@dataclass(frozen=True)
class StoredLabel:
    news_id: str
    prompt_version: str
    label: NewsClassification
    numbers_grounded: bool
    provider: str
    model: str
    prompt_sha: str
    text_hash: str
    from_cache: bool
    labeled_at_utc: datetime

    def to_row(self) -> dict[str, object]:
        return {
            "news_id": self.news_id, "prompt_version": self.prompt_version, **self.label.model_dump(),
            "numbers_grounded": self.numbers_grounded, "provider": self.provider, "model": self.model,
            "prompt_sha": self.prompt_sha, "text_hash": self.text_hash, "from_cache": self.from_cache,
            "labeled_at_utc": self.labeled_at_utc,
        }


def save_labels(db_path: Path, labels: list[StoredLabel], replace_providers: Iterable[str] = ()) -> int:
    """Insert labels in one short write transaction; existing keys are kept (idempotent).

    Exception: a stored label whose provider is in `replace_providers` (the fallback, e.g. Ollama) is replaced by a
    new label for the same key from a provider outside that set (the primary, e.g. Gemini). Returns the number of
    rows written (new keys + replaced fallback labels).
    """
    if not labels:
        return 0
    replace = sorted(set(replace_providers))
    frame = pd.DataFrame([lb.to_row() for lb in labels], columns=COLUMNS)
    frame = frame.drop_duplicates(["news_id", "prompt_version"], keep="first")
    cols = ", ".join(COLUMNS)
    with duckdb_connect(db_path, read_only=False) as con:
        for stmt in (s.strip() for s in DDL.split(";")):
            if stmt:  # one statement at a time: DuckDB 2 refuses new work while a result is pending
                con.execute(stmt).fetchall()
        con.register("new_labels", frame)
        try:
            con.execute("BEGIN TRANSACTION").fetchall()
            (replaced,) = con.execute(
                f"SELECT count(*) FROM {LABELS_TABLE} AS l JOIN new_labels AS n USING (news_id, prompt_version) "
                "WHERE list_contains(?::VARCHAR[], l.provider) AND NOT list_contains(?::VARCHAR[], n.provider)",
                [replace, replace]).fetchall()[0]
            if replaced:
                con.execute(
                    f"DELETE FROM {LABELS_TABLE} AS l USING new_labels AS n WHERE l.news_id = n.news_id "
                    "AND l.prompt_version = n.prompt_version AND list_contains(?::VARCHAR[], l.provider) "
                    "AND NOT list_contains(?::VARCHAR[], n.provider)", [replace, replace]).fetchall()
            (before,) = con.execute(f"SELECT count(*) FROM {LABELS_TABLE}").fetchall()[0]
            con.execute(f"INSERT OR IGNORE INTO {LABELS_TABLE} ({cols}) SELECT {cols} FROM new_labels").fetchall()
            (after,) = con.execute(f"SELECT count(*) FROM {LABELS_TABLE}").fetchall()[0]
            con.execute("COMMIT").fetchall()
        except Exception:
            con.execute("ROLLBACK").fetchall()
            raise
        finally:
            con.unregister("new_labels")
    written = int(after - before)
    logger.info("Saved %d labels into %s (%d replaced fallback labels, %d already present)", written, LABELS_TABLE,
                replaced, len(frame) - written)
    return written
