"""Final labels in DuckDB: `enrichment.news_labels`, key (news_id, prompt_version), insert-only."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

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
    PRIMARY KEY (news_id, prompt_version)
);
"""

COLUMNS = ["news_id", "prompt_version", "relevance", "direction_brl", "confidence", "topic", "horizon",
           "rationale", "numbers_grounded", "provider", "model", "prompt_sha", "text_hash", "from_cache",
           "labeled_at_utc"]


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


def save_labels(db_path: Path, labels: list[StoredLabel]) -> int:
    """Insert labels in one short write transaction; existing keys are kept (idempotent).

    Returns the number of rows actually inserted.
    """
    if not labels:
        return 0
    frame = pd.DataFrame([lb.to_row() for lb in labels], columns=COLUMNS)
    frame = frame.drop_duplicates(["news_id", "prompt_version"], keep="first")
    with duckdb_connect(db_path, read_only=False) as con:
        for stmt in (s.strip() for s in DDL.split(";")):
            if stmt:  # one statement at a time: DuckDB 2 refuses new work while a result is pending
                con.execute(stmt).fetchall()
        (before,) = con.execute(f"SELECT count(*) FROM {LABELS_TABLE}").fetchall()[0]
        con.register("new_labels", frame)
        try:
            con.execute(f"INSERT OR IGNORE INTO {LABELS_TABLE} SELECT {', '.join(COLUMNS)} FROM new_labels").fetchall()
        finally:
            con.unregister("new_labels")
        (after,) = con.execute(f"SELECT count(*) FROM {LABELS_TABLE}").fetchall()[0]
    inserted = int(after - before)
    logger.info("Saved %d new labels into %s (%d already present)", inserted, LABELS_TABLE, len(frame) - inserted)
    return inserted
