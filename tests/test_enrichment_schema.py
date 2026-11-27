"""Unit tests for enrichment.schema and the pure helpers of enrichment.classifier (no network)."""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from pydantic import ValidationError

from enrichment.classifier import build_prompt, load_prompt, numbers_grounded, parse_batch_answer
from enrichment.config import PROMPTS_DIR
from enrichment.schema import RATIONALE_MAX, NewsClassification, batch_json_schema
from tests.enrichment_fakes import item, label


def _cls(**over):
    row = label("n1", **over)
    row.pop("id")
    return NewsClassification.model_validate(row)


# ------------------------------------------------------------------ Pydantic model
@pytest.mark.parametrize("fld", ["relevance", "confidence"])
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_scores_outside_0_1_are_rejected(fld, value):
    with pytest.raises(ValidationError):
        _cls(**{fld: value})


@pytest.mark.parametrize("fld", ["relevance", "confidence"])
@pytest.mark.parametrize("value", [0, 0.0, 1, 1.0])
def test_scores_on_the_edges_are_accepted(fld, value):
    assert getattr(_cls(**{fld: value}), fld) == value


@pytest.mark.parametrize("fld,bad", [("direction_brl", "positivo"), ("topic", "economia"), ("horizon", "agora"),
                                     ("direction_brl", "Neutro"), ("horizon", "")])
def test_enums_reject_unknown_values(fld, bad):
    with pytest.raises(ValidationError):
        _cls(**{fld: bad})


def test_horizon_null_or_missing_is_none():
    assert _cls(horizon=None).horizon is None
    row = label("n1")
    row.pop("id"), row.pop("horizon")
    assert NewsClassification.model_validate(row).horizon is None


def test_long_rationale_is_truncated_with_ellipsis():
    out = _cls(rationale="a" * 500).rationale
    assert len(out) == RATIONALE_MAX and out.endswith("…")


def test_rationale_whitespace_is_collapsed_and_exact_200_kept():
    assert _cls(rationale="  dólar \n sobe  ").rationale == "dólar sobe"
    assert _cls(rationale="b" * RATIONALE_MAX).rationale == "b" * RATIONALE_MAX


@pytest.mark.parametrize("empty", ["", "   ", "\n"])
def test_empty_rationale_is_rejected(empty):
    with pytest.raises(ValidationError):
        _cls(rationale=empty)


def test_extra_fields_are_ignored():
    assert not hasattr(_cls(foo="bar"), "foo")


def test_batch_json_schema_has_no_defs_or_refs_and_id_first():
    schema = batch_json_schema()
    dumped = json.dumps(schema)
    assert "$defs" not in dumped and "$ref" not in dumped
    item_schema = schema["properties"]["labels"]["items"]
    assert list(item_schema["properties"])[0] == "id"
    assert set(item_schema["required"]) >= {"id", "relevance", "direction_brl", "confidence", "topic", "rationale"}
    assert item_schema["properties"]["direction_brl"]["enum"] == ["fortalece_real", "enfraquece_real", "neutro"]


# ------------------------------------------------------------------ parse_batch_answer
SENT = ["n1", "n2", "n3"]


def _ans(*rows):
    return json.dumps({"labels": list(rows)})


def test_parse_all_valid():
    valid, missing, extra = parse_batch_answer(_ans(*(label(i) for i in SENT)), SENT)
    assert set(valid) == set(SENT) and missing == [] and extra == 0


@pytest.mark.parametrize("text", ["not json", '{"labels": ', "", "```json\n{}\n```"])
def test_parse_invalid_json_resends_everything(text):
    assert parse_batch_answer(text, SENT) == ({}, SENT, 0)


@pytest.mark.parametrize("text", ['{"items": []}', '{"labels": {"n1": {}}}', "null", "42", '"labels"'])
def test_parse_without_labels_list_resends_everything(text):
    assert parse_batch_answer(text, SENT) == ({}, SENT, 0)


def test_parse_accepts_a_bare_list():
    valid, missing, _ = parse_batch_answer(json.dumps([label("n1"), label("n2"), label("n3")]), SENT)
    assert set(valid) == set(SENT) and missing == []


def test_parse_missing_id_is_resent_in_order():
    valid, missing, extra = parse_batch_answer(_ans(label("n2")), SENT)
    assert set(valid) == {"n2"} and missing == ["n1", "n3"] and extra == 0


def test_parse_extra_and_unknown_ids_are_dropped():
    valid, missing, extra = parse_batch_answer(
        _ans(*(label(i) for i in SENT), label("n99"), {"no_id": 1}, "garbage", label(" n1 ".strip() + "x")), SENT)
    assert set(valid) == set(SENT) and missing == [] and extra == 4


def test_parse_id_with_spaces_is_stripped():
    valid, _, _ = parse_batch_answer(_ans(label(" n1 "), label("n2"), label("n3")), SENT)
    assert "n1" in valid


def test_parse_duplicated_id_trusts_none_and_resends():
    valid, missing, extra = parse_batch_answer(
        _ans(label("n1"), label("n1", direction_brl="fortalece_real"), label("n2"), label("n3")), SENT)
    assert "n1" not in valid and missing == ["n1"] and extra == 1


def test_parse_invalid_item_is_isolated():
    valid, missing, extra = parse_batch_answer(_ans(label("n1", relevance=3), label("n2"), label("n3", topic="x")), SENT)
    assert set(valid) == {"n2"} and missing == ["n1", "n3"] and extra == 0


# ------------------------------------------------------------------ prompt helpers
def test_build_prompt_has_short_ids_date_and_no_news_id():
    it = item("secret-news-id-123", "Dólar sobe a R$ 5,22", "Com eleição no radar")
    it = it.model_copy(update={"published_at_utc": datetime(2026, 9, 28, 7)})
    prompt = build_prompt("X\n{news_json}", [("n1", it), ("n2", item("b", "Sem descrição"))])
    payload = json.loads(prompt.split("\n", 1)[1])
    assert payload[0] == {"id": "n1", "date": "2026-09-28", "title": "Dólar sobe a R$ 5,22",
                          "description": "Com eleição no radar"}
    assert payload[1] == {"id": "n2", "title": "Sem descrição"}
    assert "secret-news-id-123" not in prompt and "Dólar" in prompt  # ensure_ascii=False


def test_load_prompt_v1_has_placeholder_and_stable_sha():
    t1, sha1 = load_prompt(PROMPTS_DIR / "classify_v1.txt")
    _, sha2 = load_prompt(PROMPTS_DIR / "classify_v1.txt")
    assert "{news_json}" in t1 and sha1 == sha2 and len(sha1) == 12


def test_load_prompt_without_placeholder_fails(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("sem placeholder", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prompt(p)


# ------------------------------------------------------------------ numbers_grounded
@pytest.mark.parametrize("rationale,expected", [
    ("Dólar a 5.22 reflete eleição", True),          # 5,22 vs 5.22
    ("Dólar a R$ 5,22 e alta de 0,83%", True),
    ("Sem números na justificativa", True),
    ("Dólar pode ir a R$ 6,50", False),             # invented
    ("Alta de 0,8%", False),                         # rounded = not in the text
    ("Selic a 15% pressiona", False),
])
def test_numbers_grounded(rationale, expected):
    it = item("a", "Ibovespa fecha estável e dólar sobe 0,83%, a R$ 5,22", None)
    assert numbers_grounded(rationale, it) is expected


def test_numbers_grounded_uses_description_too():
    it = item("a", "Fluxo cambial negativo", "Saída de US$ 765 milhões até dia 13")
    assert numbers_grounded("Saída de 765 milhões", it) is True
