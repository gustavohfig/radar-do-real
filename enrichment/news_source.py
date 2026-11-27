"""Where the articles to classify come from: DuckDB bronze (default) or a JSONL file.

The news schema belongs to the ingestion (Phase 4) and may still change: the ONLY place that
knows its table/column names is `NEWS_SQL` + `_row_to_item` below.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

from enrichment.db import duckdb_connect, table_exists
from enrichment.schema import NewsItem
from enrichment.store import LABELS_TABLE

logger = logging.getLogger("enrichment.news_source")

NEWS_TABLE = "bronze.news"

# Articles of the source table, newest first. `{not_labeled}` is filled only when the label
# table already exists (a read-only connection cannot create it).
NEWS_SQL = f"""
SELECT n.news_id, n.title, n.description, n.published_at_utc, n.language
FROM {NEWS_TABLE} AS n
WHERE (CAST(? AS DATE) IS NULL OR n.published_at_utc >= CAST(? AS DATE))
  {{not_labeled}}
ORDER BY n.published_at_utc DESC, n.news_id
LIMIT ?
"""
NOT_LABELED_SQL = (f"AND NOT EXISTS (SELECT 1 FROM {LABELS_TABLE} AS l "
                   "WHERE l.news_id = n.news_id AND l.prompt_version = ?)")


def _row_to_item(row: tuple[Any, ...]) -> NewsItem:
    news_id, title, description, published_at, language = row
    return NewsItem(news_id=news_id, title=title, description=description,
                    published_at_utc=published_at, language=language)


def load_from_db(db_path: Path, prompt_version: str, limit: int, since: date | None = None,
                 include_labeled: bool = False) -> list[NewsItem]:
    """Articles from bronze not yet labeled with `prompt_version` (read-only, short connection)."""
    with duckdb_connect(db_path, read_only=True) as con:
        if not table_exists(con, NEWS_TABLE):
            logger.warning("Table %s does not exist yet", NEWS_TABLE)
            return []
        params: list[Any] = [since, since]
        filter_sql = ""
        if not include_labeled and table_exists(con, LABELS_TABLE):
            filter_sql = NOT_LABELED_SQL
            params.append(prompt_version)
        params.append(limit)
        rows = con.execute(NEWS_SQL.format(not_labeled=filter_sql), params).fetchall()
    return [_row_to_item(r) for r in rows]


def load_from_jsonl(path: Path, limit: int, since: date | None = None) -> list[NewsItem]:
    """Articles from a JSONL file: {"news_id"|"id", "title", "description"?, "published_at_utc"?}."""
    items: list[NewsItem] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            rec.setdefault("news_id", rec.get("id"))
            item = NewsItem.model_validate({k: rec.get(k) for k in NewsItem.model_fields})
            if since and item.published_at_utc and item.published_at_utc < datetime.combine(since, datetime.min.time()):
                continue
            items.append(item)
            if len(items) >= limit:
                break
    logger.info("Read %d articles from %s", len(items), path.name)
    return items


def already_labeled(db_path: Path, news_ids: list[str], prompt_version: str) -> set[str]:
    """Subset of `news_ids` that already has a label for `prompt_version` (for --input runs)."""
    if not news_ids:
        return set()
    with duckdb_connect(db_path, read_only=True) as con:
        if not table_exists(con, LABELS_TABLE):
            return set()
        rows = con.execute(
            f"SELECT news_id FROM {LABELS_TABLE} WHERE prompt_version = ? AND news_id IN "
            f"(SELECT unnest(?::VARCHAR[]))", [prompt_version, news_ids]).fetchall()
    return {r[0] for r in rows}
