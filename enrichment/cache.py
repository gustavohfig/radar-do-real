"""Response cache and call log in SQLite (outside DuckDB, under data/llm_cache/).

* `label_cache`: one row per cache key = sha256(normalized text | model | prompt_version | prompt_sha).
  Same text + same model + same prompt is never sent to the LLM again.
* `call_log`: one row per LLM request (provider, model, items, tokens, status). Drives the
  daily budget, counted per Pacific-time day (the Gemini free tier RPD resets at midnight PT).

The API key never reaches this module.
"""

from __future__ import annotations

import hashlib
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from enrichment.schema import NewsClassification

QUOTA_TZ = ZoneInfo("America/Los_Angeles")

_DDL = """
CREATE TABLE IF NOT EXISTS label_cache (
    cache_key      TEXT PRIMARY KEY,
    text_hash      TEXT NOT NULL,
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    label_json     TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS call_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc         TEXT NOT NULL,
    quota_day      TEXT NOT NULL,   -- Pacific-time date of the call
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    n_items        INTEGER NOT NULL,
    prompt_tokens  INTEGER,
    output_tokens  INTEGER,
    total_tokens   INTEGER,
    latency_s      REAL,
    status         TEXT NOT NULL    -- ok | error:<kind>
);
CREATE INDEX IF NOT EXISTS call_log_day ON call_log (provider, quota_day);
"""


def normalize_text(title: str, description: str | None) -> str:
    """Canonical text of an article for hashing: NFKC, lowercase, single spaces."""
    raw = f"{title}\n{description or ''}"
    return " ".join(unicodedata.normalize("NFKC", raw).lower().split())


def text_hash(title: str, description: str | None) -> str:
    return hashlib.sha256(normalize_text(title, description).encode("utf-8")).hexdigest()


def make_cache_key(t_hash: str, model: str, prompt_version: str, prompt_sha: str) -> str:
    return hashlib.sha256(f"{t_hash}|{model}|{prompt_version}|{prompt_sha}".encode("utf-8")).hexdigest()


def quota_day(now_utc: datetime | None = None) -> str:
    """Pacific-time date (YYYY-MM-DD) used to count the daily budget."""
    now_utc = now_utc or datetime.now(timezone.utc)
    return now_utc.astimezone(QUOTA_TZ).date().isoformat()


@dataclass(frozen=True)
class CallRecord:
    provider: str
    model: str
    prompt_version: str
    n_items: int
    prompt_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    latency_s: float
    status: str


class LabelCache:
    """Thin SQLite wrapper; one short connection per operation (safe across processes)."""

    def __init__(self, path: Path, read_only: bool = False) -> None:
        """`read_only=True` (dry-run) never creates the file or the tables: reads of a missing cache are empty."""
        self.path = path
        self.read_only = read_only
        if read_only:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.executescript(_DDL)

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
        return sqlite3.connect(self.path, timeout=30)

    def _readable(self) -> bool:
        return not self.read_only or self.path.exists()

    def get_many(self, keys: list[str]) -> dict[str, NewsClassification]:
        """Cached classifications for the given keys (missing keys are absent)."""
        out: dict[str, NewsClassification] = {}
        if not self._readable():
            return out
        with closing(self._connect()) as con:
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                marks = ",".join("?" * len(chunk))
                for key, payload in con.execute(
                        f"SELECT cache_key, label_json FROM label_cache WHERE cache_key IN ({marks})", chunk):
                    out[key] = NewsClassification.model_validate_json(payload)
        return out

    def put(self, key: str, t_hash: str, provider: str, model: str, prompt_version: str,
            label: NewsClassification) -> None:
        """Insert a label (first write wins: a key is never overwritten)."""
        if self.read_only:
            raise RuntimeError("LabelCache opened read-only")
        with closing(self._connect()) as con, con:
            con.execute(
                "INSERT OR IGNORE INTO label_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                (key, t_hash, provider, model, prompt_version, label.model_dump_json(),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )

    def log_call(self, rec: CallRecord, now_utc: datetime | None = None) -> None:
        if self.read_only:
            raise RuntimeError("LabelCache opened read-only")
        now_utc = now_utc or datetime.now(timezone.utc)
        with closing(self._connect()) as con, con:
            con.execute(
                "INSERT INTO call_log (ts_utc, quota_day, provider, model, prompt_version, n_items, "
                "prompt_tokens, output_tokens, total_tokens, latency_s, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now_utc.isoformat(timespec="seconds"), quota_day(now_utc), rec.provider, rec.model,
                 rec.prompt_version, rec.n_items, rec.prompt_tokens, rec.output_tokens, rec.total_tokens,
                 round(rec.latency_s, 3), rec.status),
            )

    def calls_today(self, provider: str, now_utc: datetime | None = None) -> int:
        """Requests sent to `provider` in the current Pacific-time day (errors included:
        a rejected request still counts against RPD on the server side)."""
        if not self._readable():
            return 0
        with closing(self._connect()) as con:
            (n,) = con.execute("SELECT count(*) FROM call_log WHERE provider = ? AND quota_day = ?",
                               (provider, quota_day(now_utc))).fetchone()
        return int(n)

    def quota_exhausted_today(self, provider: str, now_utc: datetime | None = None) -> bool:
        """True if `provider` already answered a daily-quota 429 in the current Pacific-time day: the free tier RPD
        resets only at midnight PT, so the next runs of the same day skip the provider without a request."""
        if not self._readable():
            return False
        with closing(self._connect()) as con:
            (n,) = con.execute("SELECT count(*) FROM call_log WHERE provider = ? AND quota_day = ? AND status = ?",
                               (provider, quota_day(now_utc), "error:quota_exhausted")).fetchone()
        return int(n) > 0

    def usage_summary(self) -> list[dict[str, object]]:
        """Calls and tokens per day/provider (for the CLI summary and the report)."""
        with closing(self._connect()) as con:
            rows = con.execute(
                "SELECT quota_day, provider, model, count(*), sum(n_items), sum(prompt_tokens), "
                "sum(output_tokens), sum(total_tokens), sum(status = 'ok') FROM call_log "
                "GROUP BY 1, 2, 3 ORDER BY 1, 2, 3").fetchall()
        cols = ["quota_day", "provider", "model", "calls", "items", "prompt_tokens", "output_tokens",
                "total_tokens", "ok_calls"]
        return [dict(zip(cols, r)) for r in rows]

