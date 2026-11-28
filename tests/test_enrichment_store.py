"""Unit tests for enrichment.store, enrichment.news_source, enrichment.db and the CLI (temp DuckDB, no network)."""

from __future__ import annotations

import json
from datetime import date, datetime

import duckdb
import pytest

from enrichment import classify_news, db
from enrichment.classifier import ProviderSlot
from enrichment.news_source import already_labeled, load_from_db, load_from_jsonl
from enrichment.providers import GeminiProvider, OllamaProvider
from enrichment.ratelimit import RateLimiter
from enrichment.schema import NewsClassification
from enrichment.store import LABELS_TABLE, StoredLabel, save_labels
from tests.enrichment_fakes import FakeProvider, label

T0 = datetime(2026, 11, 27, 10, 0)


def stored(news_id: str, pv: str = "classify_v1", **over) -> StoredLabel:
    row = label("n1", **over)
    row.pop("id")
    return StoredLabel(news_id=news_id, prompt_version=pv, label=NewsClassification.model_validate(row),
                       numbers_grounded=True, provider="gemini", model="m", prompt_sha="abc", text_hash="h",
                       from_cache=False, labeled_at_utc=T0)


def make_news_db(path, rows):
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA bronze; CREATE TABLE bronze.news (news_id VARCHAR PRIMARY KEY, title VARCHAR, "
                    "description VARCHAR, published_at_utc TIMESTAMP, language VARCHAR, extra VARCHAR)")
        con.executemany("INSERT INTO bronze.news VALUES (?, ?, ?, ?, 'pt-BR', 'x')", rows)


NEWS = [("a", "Dólar sobe com fiscal", None, datetime(2026, 11, 20, 12)),
        ("b", "Copom mantém Selic", "Decisão unânime", datetime(2026, 11, 25, 9)),
        ("c", "Fed sobe juros", None, datetime(2026, 11, 26, 18))]


# ------------------------------------------------------------------ store
def test_save_labels_is_idempotent(tmp_path):
    path = tmp_path / "r.duckdb"
    assert save_labels(path, [stored("a"), stored("b")]) == 2
    assert save_labels(path, [stored("a", direction_brl="fortalece_real"), stored("b"), stored("c")]) == 1
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute(f"SELECT news_id, direction_brl FROM {LABELS_TABLE} ORDER BY 1").fetchall()
    assert rows == [("a", "enfraquece_real"), ("b", "enfraquece_real"), ("c", "enfraquece_real")]  # first write wins


def test_save_labels_same_news_other_prompt_version_is_a_new_row(tmp_path):
    path = tmp_path / "r.duckdb"
    assert save_labels(path, [stored("a"), stored("a", pv="classify_v2")]) == 2


def test_save_labels_dedupes_inside_one_call_and_handles_all_null_horizon(tmp_path):
    path = tmp_path / "r.duckdb"
    assert save_labels(path, [stored("a", horizon=None), stored("a", horizon=None), stored("b", horizon=None)]) == 2
    with duckdb.connect(str(path), read_only=True) as con:
        assert con.execute(f"SELECT count(*) FROM {LABELS_TABLE} WHERE horizon IS NULL").fetchone() == (2,)
        types = dict(con.execute(f"SELECT column_name, data_type FROM information_schema.columns "
                                 f"WHERE table_schema='enrichment' AND table_name='news_labels'").fetchall())
    assert types["horizon"] == "VARCHAR" and types["labeled_at_utc"] == "TIMESTAMP"


def test_save_labels_empty_does_not_touch_the_db(tmp_path):
    assert save_labels(tmp_path / "none.duckdb", []) == 0 and not (tmp_path / "none.duckdb").exists()


# ------------------------------------------------------------------ news_source
def test_load_from_db_without_labels_table(tmp_path):
    path = tmp_path / "r.duckdb"
    make_news_db(path, NEWS)
    out = load_from_db(path, "classify_v1", limit=10)
    assert [i.news_id for i in out] == ["c", "b", "a"]  # newest first
    assert out[1].description == "Decisão unânime" and out[0].language == "pt-BR"


def test_load_from_db_excludes_labeled_for_the_same_prompt_only(tmp_path):
    path = tmp_path / "r.duckdb"
    make_news_db(path, NEWS)
    save_labels(path, [stored("c"), stored("b", pv="classify_v0")])
    assert [i.news_id for i in load_from_db(path, "classify_v1", 10)] == ["b", "a"]
    assert [i.news_id for i in load_from_db(path, "classify_v1", 10, include_labeled=True)] == ["c", "b", "a"]
    assert [i.news_id for i in load_from_db(path, "classify_v1", 1)] == ["b"]  # limit after the filter


def test_load_from_db_since(tmp_path):
    path = tmp_path / "r.duckdb"
    make_news_db(path, NEWS)
    assert [i.news_id for i in load_from_db(path, "classify_v1", 10, since=date(2026, 11, 25))] == ["c", "b"]


def test_load_from_db_without_news_table_returns_empty(tmp_path):
    path = tmp_path / "r.duckdb"
    duckdb.connect(str(path)).close()
    assert load_from_db(path, "classify_v1", 10) == []


def test_load_from_db_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_from_db(tmp_path / "missing.duckdb", "classify_v1", 10)


def test_already_labeled(tmp_path):
    path = tmp_path / "r.duckdb"
    make_news_db(path, NEWS)
    assert already_labeled(path, ["a", "b"], "classify_v1") == set()
    save_labels(path, [stored("a")])
    assert already_labeled(path, ["a", "b"], "classify_v1") == {"a"}
    assert already_labeled(path, [], "classify_v1") == set()


def _jsonl(tmp_path, recs):
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n\n", encoding="utf-8")
    return p


def test_load_from_jsonl_accepts_id_or_news_id_and_limit(tmp_path):
    p = _jsonl(tmp_path, [{"id": "x1", "title": "T1"}, {"news_id": "x2", "title": "T2", "description": "D"},
                          {"id": "x3", "title": "T3", "url": "ignored"}])
    out = load_from_jsonl(p, limit=2)
    assert [(i.news_id, i.title, i.description) for i in out] == [("x1", "T1", None), ("x2", "T2", "D")]


def test_load_from_jsonl_since_naive(tmp_path):
    p = _jsonl(tmp_path, [{"id": "old", "title": "T", "published_at_utc": "2026-11-01T10:00:00"},
                          {"id": "new", "title": "T", "published_at_utc": "2026-11-26T10:00:00"}])
    assert [i.news_id for i in load_from_jsonl(p, 10, since=date(2026, 11, 20))] == ["new"]


def test_load_from_jsonl_since_with_timezone(tmp_path):
    p = _jsonl(tmp_path, [{"id": "new", "title": "T", "published_at_utc": "2026-11-26T10:00:00Z"},
                          {"id": "edge", "title": "T", "published_at_utc": "2026-11-19T23:30:00-03:00"},  # 20/11 02:30Z
                          {"id": "old", "title": "T", "published_at_utc": "2026-11-20T01:00:00+03:00"},   # 19/11 22:00Z
                          {"id": 123, "title": "T", "published_at_utc": "2026-11-26T10:00:00"}])
    assert [i.news_id for i in load_from_jsonl(p, 10, since=date(2026, 11, 20))] == ["new", "edge", "123"]


# ------------------------------------------------------------------ db lock retry
def test_duckdb_connect_retries_on_lock(tmp_path, monkeypatch):
    path = tmp_path / "r.duckdb"
    duckdb.connect(str(path)).close()
    real = duckdb.connect
    calls, sleeps = [], []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise duckdb.IOException("Could not set lock on file: Conflicting lock is held")
        return real(*a, **k)

    monkeypatch.setattr(db.duckdb, "connect", flaky)
    with db.duckdb_connect(path, read_only=True, sleep=sleeps.append, wait_s=1.5) as con:
        assert con.execute("select 1").fetchone() == (1,)
    assert len(calls) == 3 and sleeps == [1.5, 1.5]


def test_duckdb_connect_gives_up_after_retries_and_on_other_errors(tmp_path, monkeypatch):
    path = tmp_path / "r.duckdb"
    duckdb.connect(str(path)).close()
    sleeps = []
    monkeypatch.setattr(db.duckdb, "connect",
                        lambda *a, **k: (_ for _ in ()).throw(duckdb.IOException("being used by another process")))
    with pytest.raises(duckdb.IOException):
        with db.duckdb_connect(path, read_only=True, retries=3, sleep=sleeps.append):
            pass
    assert len(sleeps) == 2
    monkeypatch.setattr(db.duckdb, "connect",
                        lambda *a, **k: (_ for _ in ()).throw(duckdb.IOException("corrupted file")))
    with pytest.raises(duckdb.IOException):
        with db.duckdb_connect(path, read_only=True, retries=3, sleep=sleeps.append):
            pass
    assert len(sleeps) == 2  # not a lock error: no retry


# ------------------------------------------------------------------ CLI
@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """Isolated settings: temp DuckDB + cache, fake key, no real provider may be called."""
    monkeypatch.setenv("RADAR_DB_PATH", str(tmp_path / "radar.duckdb"))
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("GEMINI_API_KEY", "SEGREDO")
    monkeypatch.setenv("LLM_PROMPT_VERSION", "classify_v1")
    for var in ("LLM_BATCH_SIZE", "GEMINI_DAILY_BUDGET", "LLM_FALLBACK_OLLAMA"):
        monkeypatch.delenv(var, raising=False)

    def boom(*a, **k):
        raise AssertionError("a real provider was called")

    monkeypatch.setattr(GeminiProvider, "generate_json", boom)
    monkeypatch.setattr(OllamaProvider, "generate_json", boom)
    monkeypatch.setattr(OllamaProvider, "check_available", boom)
    return tmp_path


def _cache_rows(tmp_path):
    import sqlite3
    with sqlite3.connect(tmp_path / "cache" / "llm_cache.sqlite") as con:
        return [con.execute(f"select count(*) from {t}").fetchone()[0] for t in ("label_cache", "call_log")]


def test_cli_dry_run_makes_no_call_and_no_write(cli_env, capsys):
    make_news_db(cli_env / "radar.duckdb", NEWS)
    assert classify_news.main(["--dry-run", "--limit", "10"]) == 0
    out = capsys.readouterr().out
    assert "Artigos a classificar: 3" in out and "a enviar: 3" in out and "requisições estimadas: 1" in out
    assert "SEGREDO" not in out
    with duckdb.connect(str(cli_env / "radar.duckdb"), read_only=True) as con:
        assert con.execute("select count(*) from information_schema.schemata where schema_name='enrichment'"
                           ).fetchone() == (0,)
    assert not (cli_env / "cache" / "llm_cache.sqlite").exists()   # dry-run never creates the SQLite cache


def test_cli_dry_run_with_input_does_not_create_the_db(cli_env, capsys):
    p = _jsonl(cli_env, [{"id": "x1", "title": "Dólar sobe"}, {"news_id": "x2", "title": "Dólar cai"}])
    assert classify_news.main(["--dry-run", "--input", str(p)]) == 0
    assert "Artigos a classificar: 2" in capsys.readouterr().out
    assert not (cli_env / "radar.duckdb").exists()


def test_cli_input_classifies_and_saves_with_fake_provider(cli_env, monkeypatch, capsys):
    fake = FakeProvider(model="fake-model")
    slot = ProviderSlot(fake, RateLimiter(100, clock=lambda: 0.0, sleep=lambda s: None), 100)
    monkeypatch.setattr(classify_news, "build_slots", lambda cfg, args: [slot])
    p = _jsonl(cli_env, [{"id": "x1", "title": "Dólar sobe"}, {"news_id": "x2", "title": "Dólar cai"}])
    assert classify_news.main(["--input", str(p)]) == 0
    assert fake.calls == 1 and "Gravados em enrichment.news_labels: 2 novos" in capsys.readouterr().out
    # second run: already labeled ids are skipped before reaching the classifier
    assert classify_news.main(["--input", str(p)]) == 0
    assert fake.calls == 1 and "Artigos a classificar: 0" in capsys.readouterr().out
    # --include-labeled: read again, served by the cache, nothing new inserted
    assert classify_news.main(["--input", str(p), "--include-labeled"]) == 0
    out = capsys.readouterr().out
    assert fake.calls == 1 and "cache: 2" in out and "2 novos" not in out


def test_cli_build_slots_chain(cli_env):
    cfg = classify_news.Settings()
    names = lambda argv: [s.provider.name for s in classify_news.build_slots(cfg, classify_news.parse_args(argv))]  # noqa: E731
    assert names([]) == ["gemini", "ollama"]
    assert names(["--no-fallback"]) == ["gemini"]
    assert names(["--provider", "ollama"]) == ["ollama"]
    assert classify_news.build_slots(cfg, classify_news.parse_args(["--budget", "7"]))[0].daily_budget == 7
