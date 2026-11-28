"""Where the articles to classify come from: DuckDB bronze (default) or a JSONL file.

The news schema belongs to the ingestion (Phase 4) and may still change: the ONLY place that
knows its table/column names is `NEWS_SQL` + `_row_to_item` below.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import duckdb

from enrichment.db import duckdb_connect, table_exists
from enrichment.news_filters import is_noise
from enrichment.schema import NewsItem
from enrichment.store import LABELS_TABLE

logger = logging.getLogger("enrichment.news_source")

NEWS_TABLE = "bronze.news"

# Articles of the source table, newest first. `{not_labeled}` is filled only when the label
# table already exists (a read-only connection cannot create it); `{noise}` drops the titles that
# enrichment.news_filters marks as noise (they are never sent to the LLM, so they are never labeled).
NEWS_SQL = f"""
SELECT n.news_id, n.title, n.description, n.published_at_utc, n.language
FROM {NEWS_TABLE} AS n
WHERE (CAST(? AS DATE) IS NULL OR n.published_at_utc >= CAST(? AS DATE))
  {{not_labeled}}
  {{noise}}
ORDER BY n.published_at_utc DESC, n.news_id
LIMIT ?
"""
# A label from a provider in `relabel_providers` (the fallback, e.g. Ollama) does not count as "labeled": the
# article is read again so the primary provider can replace it (see store.save_labels(replace_providers=...)).
NOT_LABELED_SQL = (f"AND NOT EXISTS (SELECT 1 FROM {LABELS_TABLE} AS l "
                   "WHERE l.news_id = n.news_id AND l.prompt_version = ? "
                   "AND NOT list_contains(?::VARCHAR[], l.provider))")
NOISE_SQL = "AND NOT radar_is_noise(n.title)"
NOISE_UDF = "radar_is_noise"


def _row_to_item(row: tuple[Any, ...]) -> NewsItem:
    news_id, title, description, published_at, language = row
    return NewsItem(news_id=news_id, title=title, description=description,
                    published_at_utc=published_at, language=language)


def load_from_db(db_path: Path, prompt_version: str, limit: int, since: date | None = None,
                 include_labeled: bool = False, noise_filter: bool = True,
                 relabel_providers: Iterable[str] = ()) -> list[NewsItem]:
    """Articles from bronze not yet labeled with `prompt_version` (read-only, short connection).

    `noise_filter` drops obvious noise (enrichment.news_filters); `relabel_providers` lists providers whose labels
    are read again (fallback labels to be upgraded by the primary provider).
    """
    with duckdb_connect(db_path, read_only=True) as con:
        if not table_exists(con, NEWS_TABLE):
            logger.warning("Table %s does not exist yet", NEWS_TABLE)
            return []
        params: list[Any] = [since, since]
        filter_sql = ""
        if not include_labeled and table_exists(con, LABELS_TABLE):
            filter_sql = NOT_LABELED_SQL
            params += [prompt_version, list(relabel_providers)]
        noise_sql = ""
        if noise_filter:
            con.create_function(NOISE_UDF, is_noise, [duckdb.sqltype("VARCHAR")], duckdb.sqltype("BOOLEAN"),
                                null_handling="special")
            noise_sql = NOISE_SQL
        params.append(limit)
        rows = con.execute(NEWS_SQL.format(not_labeled=filter_sql, noise=noise_sql), params).fetchall()
    return [_row_to_item(r) for r in rows]


def _as_utc_naive(ts: datetime) -> datetime:
    """Naive UTC datetime (tz-aware values are converted, naive ones are taken as UTC already)."""
    return ts.astimezone(timezone.utc).replace(tzinfo=None) if ts.tzinfo is not None else ts


def load_from_jsonl(path: Path, limit: int, since: date | None = None,
                    noise_filter: bool = True) -> list[NewsItem]:
    """Articles from a JSONL file: {"news_id"|"id", "title", "description"?, "published_at_utc"?}.

    A numeric id is read as text (123 -> "123"); a tz-aware `published_at_utc` is compared in UTC with `since`.
    """
    items: list[NewsItem] = []
    since_dt = datetime.combine(since, datetime.min.time()) if since else None
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("news_id") is None:
                rec["news_id"] = rec.get("id")
            if isinstance(rec.get("news_id"), (int, float)) and not isinstance(rec["news_id"], bool):
                rec["news_id"] = str(rec["news_id"])
            item = NewsItem.model_validate({k: rec.get(k) for k in NewsItem.model_fields})
            if since_dt and item.published_at_utc and _as_utc_naive(item.published_at_utc) < since_dt:
                continue
            if noise_filter and is_noise(item.title):
                logger.debug("Skipping noise title (line %d)", n)
                continue
            items.append(item)
            if len(items) >= limit:
                break
    logger.info("Read %d articles from %s", len(items), path.name)
    return items


def already_labeled(db_path: Path, news_ids: list[str], prompt_version: str,
                    relabel_providers: Iterable[str] = ()) -> set[str]:
    """Subset of `news_ids` that already has a label for `prompt_version` (for --input runs); labels from
    `relabel_providers` do not count."""
    if not news_ids:
        return set()
    with duckdb_connect(db_path, read_only=True) as con:
        if not table_exists(con, LABELS_TABLE):
            return set()
        rows = con.execute(
            f"SELECT news_id FROM {LABELS_TABLE} WHERE prompt_version = ? AND news_id IN "
            f"(SELECT unnest(?::VARCHAR[])) AND NOT list_contains(?::VARCHAR[], provider)",
            [prompt_version, news_ids, list(relabel_providers)]).fetchall()
    return {r[0] for r in rows}
