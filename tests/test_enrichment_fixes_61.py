"""Pending items 6.1: noise filter, daily-quota memory, empty answers, fallback-label upgrade, numbers, schema, CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pytest

from enrichment import classify_news
from enrichment.cache import CallRecord, LabelCache
from enrichment.classifier import ProviderSlot, numbers_grounded
from enrichment.news_filters import is_noise, noise_reason
from enrichment.news_source import already_labeled, load_from_db, load_from_jsonl
from enrichment.providers import EmptyResponse, GeminiProvider, OllamaProvider, QuotaExhausted
from enrichment.ratelimit import RateLimiter
from enrichment.schema import NewsItem, batch_json_schema
from enrichment.store import LABELS_TABLE, save_labels
from tests.enrichment_fakes import FakeProvider, item, make_classifier
from tests.test_enrichment_store import NEWS, make_news_db, stored

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)   # 04:00 PT, 27/11


# --------------------------------------------------------------------------- noise filter
@pytest.mark.parametrize("title, reason", [
    ("Norman Powell News: Will play Saturday", "powell_homonym"),
    ("Glen Powell Says He Doesn't Talk Politics", "powell_homonym"),
    ("Powell Industries (POWL) stock jumps on strong markets", "powell_homonym"),
    ("Lake Powell water levels drop", "powell_homonym"),
    ("Kevin Glenn Powell Obituary Sep 28, 2026", "obituary"),
    ("Nota de falecimento: João da Silva", "obituary"),
    ("CDS-PP recorda dificuldades dos professores", "cds_pp"),
    ("Maioria PSD/CDS-PP rejeita diploma do PS", "cds_pp"),
    ("PSD e CDS propõem nova lei", "cds_pp"),
    ("Vendas de CDs nos EUA crescem 45,7%", "compact_disc"),
])
def test_noise_titles_are_dropped(title, reason) -> None:
    assert noise_reason(title) == reason


@pytest.mark.parametrize("title", [
    "Powell diz que o Fed pode cortar juros em dezembro",
    "Fed's Powell says rates will stay higher for longer",
    "Jerome Powell: inflação ainda preocupa",
    "Powell discursa em Jackson Hole e dólar recua",
    "Trump volta a atacar Powell",
    "CDS do Brasil dispara ao maior nível desde março",
    "Risco-país do Brasil sobe 26%: veja o gráfico do CDS",
    "CDS da Oracle atinge recorde de 288 pontos",
    "Spreads dos swaps de inadimplência de crédito (CDS) aumentam",
    "Dólar sobe com fiscal", "Copom mantém Selic", None, "",
])
def test_relevant_titles_are_kept(title) -> None:
    assert not is_noise(title)


@pytest.mark.parametrize("title", [
    "Powell sinaliza cautela",                      # Fed chair, but no context word in the title
    "CDS de 5 anos do Brasil recua",                # credit CDS, but '5 anos' breaks the 'CDS do Brasil' rule
    "Bank CDs pay more after the cut",              # certificates of deposit read as compact discs
])
def test_known_false_positives_of_the_noise_filter(title) -> None:
    """Documented (suggestion): these are dropped today. Measured on bronze.news: 0 of 113 'suspicious' dropped
    Powell titles were about the Fed chair and every dropped title that had a label had relevance 0."""
    assert is_noise(title)


def test_noise_filter_in_db_and_jsonl_and_opt_out(tmp_path) -> None:
    db = tmp_path / "r.duckdb"
    rows = NEWS + [("n1", "Norman Powell News: Will play Saturday", None, datetime(2026, 11, 26, 19)),
                   ("n2", "CDS-PP recorda professores", None, datetime(2026, 11, 26, 20))]
    make_news_db(db, rows)
    assert {i.news_id for i in load_from_db(db, "classify_v1", 10)} == {"a", "b", "c"}
    assert {i.news_id for i in load_from_db(db, "classify_v1", 10, noise_filter=False)} == {"a", "b", "c", "n1", "n2"}
    assert len(load_from_db(db, "classify_v1", 2)) == 2               # LIMIT applies after the filter
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps({"id": i, "title": t}) for i, t, *_ in rows), encoding="utf-8")
    assert {i.news_id for i in load_from_jsonl(p, 10)} == {"a", "b", "c"}
    assert len(load_from_jsonl(p, 10, noise_filter=False)) == 5


# --------------------------------------------------------------------------- daily quota memory
def _quota(cache: LabelCache, when: datetime, provider: str = "gemini") -> None:
    cache.log_call(CallRecord(provider, "m", "classify_v1", 25, None, None, None, 0.1, "error:quota_exhausted"),
                   now_utc=when)


def test_quota_exhausted_today_until_pacific_midnight(tmp_path) -> None:
    c = LabelCache(tmp_path / "c.sqlite")
    assert not c.quota_exhausted_today("gemini", NOW)
    _quota(c, NOW)
    assert c.quota_exhausted_today("gemini", NOW)
    assert c.quota_exhausted_today("gemini", datetime(2026, 11, 28, 7, 59, tzinfo=timezone.utc))   # 23:59 PT
    assert not c.quota_exhausted_today("gemini", datetime(2026, 11, 28, 8, 1, tzinfo=timezone.utc))  # 00:01 PT
    assert not c.quota_exhausted_today("ollama", NOW)
    c.log_call(CallRecord("gemini", "m", "v", 1, None, None, None, 0.1, "error:rate_limited"), now_utc=NOW)
    assert not LabelCache(tmp_path / "d.sqlite").quota_exhausted_today("gemini", NOW)


def test_read_only_cache_never_creates_the_file(tmp_path) -> None:
    path = tmp_path / "x" / "c.sqlite"
    ro = LabelCache(path, read_only=True)
    assert ro.get_many(["k"]) == {} and ro.calls_today("gemini") == 0 and not ro.quota_exhausted_today("gemini")
    assert not path.exists() and not path.parent.exists()
    with pytest.raises(RuntimeError):
        ro.log_call(CallRecord("gemini", "m", "v", 1, None, None, None, 0.1, "ok"))
    LabelCache(path)                                                 # created by a writer...
    assert LabelCache(path, read_only=True).calls_today("gemini") == 0  # ...then readable read-only


def test_classifier_skips_provider_after_daily_quota_and_falls_back(tmp_path) -> None:
    cache = LabelCache(tmp_path / "c.sqlite")
    g = FakeProvider(script=[QuotaExhausted("per day")])
    o = FakeProvider(name="ollama", model="qwen-fake")
    make_classifier(cache, g, o).classify([item("a")])
    assert g.calls == 1 and o.calls == 1
    g2, o2 = FakeProvider(), FakeProvider(name="ollama", model="qwen-fake")
    out = make_classifier(cache, g2, o2).classify([item("b")])       # same Pacific day (FIXED_NOW)
    assert g2.calls == 0 and o2.calls == 1 and out[0].provider == "ollama"


def test_classifier_quota_memory_uses_the_injected_clock(tmp_path) -> None:
    cache = LabelCache(tmp_path / "c.sqlite")
    _quota(cache, datetime(2026, 11, 26, 12, tzinfo=timezone.utc))   # yesterday (PT)
    g = FakeProvider()
    make_classifier(cache, g).classify([item("a")])
    assert g.calls == 1


# --------------------------------------------------------------------------- empty answers
def test_two_empty_answers_fail_the_provider_and_fall_back(tmp_path) -> None:
    cache = LabelCache(tmp_path / "c.sqlite")
    g = FakeProvider(script=[EmptyResponse("e"), EmptyResponse("e"), EmptyResponse("e")])
    o = FakeProvider(name="ollama", model="qwen-fake")
    out = make_classifier(cache, g, o, max_attempts=5).classify([item("a")])
    assert g.calls == 2 and o.calls == 1 and out[0].provider == "ollama"


def test_one_empty_answer_is_retried(tmp_path) -> None:
    g = FakeProvider(script=[EmptyResponse("e")])
    out = make_classifier(LabelCache(tmp_path / "c.sqlite"), g).classify([item("a")])
    assert g.calls == 2 and out[0].provider == "gemini"


def test_providers_raise_empty_response() -> None:
    class Resp:
        text, usage_metadata = "", None

    class Models:
        def generate_content(self, **kw):
            return Resp()

    class Client:
        models = Models()

    with pytest.raises(EmptyResponse):
        GeminiProvider("m", api_key="k", client=Client()).generate_json("p", {})

    class R:
        status_code = 200

        def json(self):
            return {"message": {"content": "  "}}

    class S:
        def post(self, *a, **k):
            return R()

    o = OllamaProvider("qwen", session=S())
    o._checked = True
    with pytest.raises(EmptyResponse):
        o.generate_json("p", {})


# --------------------------------------------------------------------------- fallback label upgrade
def _labels(db: Path) -> list[tuple]:
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(f"SELECT news_id, provider, direction_brl FROM {LABELS_TABLE} ORDER BY 1").fetchall()


def test_save_labels_replaces_fallback_with_primary_only(tmp_path) -> None:
    db = tmp_path / "r.duckdb"
    ollama = replace(stored("a", direction_brl="neutro"), provider="ollama")
    assert save_labels(db, [ollama, stored("b")]) == 2
    # without replace_providers: first write wins
    assert save_labels(db, [stored("a")]) == 0 and _labels(db)[0][1] == "ollama"
    # the primary replaces the fallback label (same key, one transaction)
    assert save_labels(db, [stored("a"), stored("c")], replace_providers=["ollama"]) == 2
    assert _labels(db) == [("a", "gemini", "enfraquece_real"), ("b", "gemini", "enfraquece_real"),
                           ("c", "gemini", "enfraquece_real")]
    # never the other way round
    assert save_labels(db, [replace(stored("b", direction_brl="neutro"), provider="ollama")],
                       replace_providers=["ollama"]) == 0
    assert _labels(db)[1] == ("b", "gemini", "enfraquece_real")


def test_relabel_providers_reads_fallback_labels_again(tmp_path) -> None:
    db = tmp_path / "r.duckdb"
    make_news_db(db, NEWS)
    save_labels(db, [replace(stored("a"), provider="ollama"), stored("b")])
    assert {i.news_id for i in load_from_db(db, "classify_v1", 10)} == {"c"}
    assert {i.news_id for i in load_from_db(db, "classify_v1", 10, relabel_providers=["ollama"])} == {"a", "c"}
    assert already_labeled(db, ["a", "b"], "classify_v1") == {"a", "b"}
    assert already_labeled(db, ["a", "b"], "classify_v1", ["ollama"]) == {"b"}


def test_old_labels_table_gets_the_new_column(tmp_path) -> None:
    db = tmp_path / "r.duckdb"
    save_labels(db, [stored("a")])
    with duckdb.connect(str(db)) as con:
        con.execute(f"ALTER TABLE {LABELS_TABLE} DROP COLUMN is_market_recap")
    assert save_labels(db, [stored("b")]) == 1
    with duckdb.connect(str(db), read_only=True) as con:
        cols = [r[0] for r in con.execute(f"DESCRIBE {LABELS_TABLE}").fetchall()]
        assert "is_market_recap" in cols
        assert con.execute(f"SELECT count(*) FROM {LABELS_TABLE} WHERE is_market_recap IS NULL").fetchone() == (2,)


# --------------------------------------------------------------------------- numbers / schema / prompt v2
@pytest.mark.parametrize("rationale, ok", [
    ("Meta de 5.000 empregos", True), ("Meta de 5000 empregos", True), ("Meta de 5,000 empregos", True),
    ("Meta de 5 empregos", False), ("Alta de 5,22%", True), ("Alta de 5.22%", True), ("Alta de 52,2%", False),
])
def test_numbers_grounded_thousands(rationale, ok) -> None:
    it = NewsItem(news_id="x", title="Governo promete 5.000 vagas e dólar sobe 5,22%")
    assert numbers_grounded(rationale, it) is ok


def test_numbers_grounded_does_not_read_decimals_as_thousands() -> None:
    it = NewsItem(news_id="x", title="Dólar a 5,22")
    assert not numbers_grounded("Dólar a 522", it)


def test_batch_schema_optional_field_only_when_asked() -> None:
    item_v1 = batch_json_schema()["properties"]["labels"]["items"]
    assert "is_market_recap" not in item_v1["properties"] and "is_market_recap" not in item_v1["required"]
    item_v2 = batch_json_schema(("is_market_recap",))["properties"]["labels"]["items"]
    assert item_v2["properties"]["is_market_recap"] == {"type": "boolean"} and "is_market_recap" in item_v2["required"]
    assert list(item_v2["properties"])[0] == "id"


def test_prompt_v2_asks_for_market_recap_and_v1_does_not(tmp_path) -> None:
    from enrichment.classifier import load_prompt
    from enrichment.config import PROMPTS_DIR
    t1, _ = load_prompt(PROMPTS_DIR / "classify_v1.txt")
    t2, _ = load_prompt(PROMPTS_DIR / "classify_v2.txt")
    c1 = make_classifier(LabelCache(tmp_path / "a.sqlite"), FakeProvider())
    assert "is_market_recap" not in json.dumps(c1.schema)
    from enrichment.classifier import NewsClassifier
    c2 = NewsClassifier(c1.slots, c1.cache, t2, "sha2", "classify_v2")
    assert "is_market_recap" in c2.schema["properties"]["labels"]["items"]["required"]
    assert "is_market_recap" not in t1


# --------------------------------------------------------------------------- CLI exit code
def test_cli_exits_2_when_texts_stay_unlabeled(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("RADAR_DB_PATH", str(tmp_path / "radar.duckdb"))
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_PROMPT_VERSION", "classify_v1")
    make_news_db(tmp_path / "radar.duckdb", NEWS)
    dead = FakeProvider(script=[QuotaExhausted("per day")], default=None)
    slot = ProviderSlot(dead, RateLimiter(100, clock=lambda: 0.0, sleep=lambda s: None), 100)
    monkeypatch.setattr(classify_news, "build_slots", lambda cfg, args: [slot])
    assert classify_news.main(["--limit", "10"]) == classify_news.EXIT_PARTIAL == 2
    assert "sem rótulo" in capsys.readouterr().out
    ok = FakeProvider()
    slot2 = ProviderSlot(ok, RateLimiter(100, clock=lambda: 0.0, sleep=lambda s: None), 100)
    monkeypatch.setattr(classify_news, "build_slots", lambda cfg, args: [slot2])
    monkeypatch.setattr(LabelCache, "quota_exhausted_today", lambda self, p, now_utc=None: False)
    assert classify_news.main(["--limit", "10"]) == 0


def test_mixed_batch_replaces_only_fallback_rows(tmp_path) -> None:
    """One batch with a fallback row to upgrade AND a primary row facing an Ollama label: only the first changes."""
    db = tmp_path / "r.duckdb"
    save_labels(db, [replace(stored("a", direction_brl="neutro"), provider="ollama"), stored("b")])
    batch = [stored("a"), replace(stored("b", direction_brl="neutro"), provider="ollama")]
    assert save_labels(db, batch, replace_providers=["ollama"]) == 1
    assert _labels(db) == [("a", "gemini", "enfraquece_real"), ("b", "gemini", "enfraquece_real")]
