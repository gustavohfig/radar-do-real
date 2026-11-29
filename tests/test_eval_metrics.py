"""Unit tests for the hand-written metrics of eval/evaluate_llm.py (no network, no LLM)."""

from __future__ import annotations

import csv
import importlib.util
import math

import pytest

from tests.conftest import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("evaluate_llm", PROJECT_ROOT / "eval" / "evaluate_llm.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


@pytest.mark.parametrize("x,b", [(0.0, "baixa"), (0.29, "baixa"), (0.3, "media"), (0.6, "media"), (0.61, "alta")])
def test_relevance_bin_cut_points(x, b):
    assert ev.relevance_bin(x) == b


def test_f1_macro_matches_hand_computation():
    gold = ["a", "a", "b", "b", "c"]
    pred = ["a", "b", "b", "b", "a"]
    macro, per = ev.f1_macro(gold, pred, ["a", "b", "c", "d"])
    assert per["a"]["f1"] == pytest.approx(0.5) and per["b"]["f1"] == pytest.approx(0.8) and per["c"]["f1"] == 0
    assert "d" not in per and macro == pytest.approx((0.5 + 0.8 + 0) / 3)
    assert ev.accuracy(gold, pred) == pytest.approx(0.6) and math.isnan(ev.accuracy([], []))
    assert ev.confusion(gold, pred, ["a", "b", "c"]) == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_golden_set_is_well_formed():
    with (PROJECT_ROOT / "eval" / "golden_set.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert 60 <= len(rows) <= 80 and len({r["news_id"] for r in rows}) == len(rows)
    assert list(rows[0]) == ["news_id", "title", "description", "published_at_utc", "relevance_bin",
                             "direction_brl", "topic", "horizon", "notes"]
    for r in rows:
        assert r["relevance_bin"] in ev.REL_BINS and r["direction_brl"] in ev.DIRECTIONS and r["topic"] in ev.TOPICS
        assert r["horizon"] in ("", "curto", "medio", "longo")
        assert (r["horizon"] == "") == (r["relevance_bin"] == "baixa")  # irrelevant <=> no horizon
        if r["relevance_bin"] == "baixa":
            assert r["direction_brl"] == "neutro"


def test_join_keeps_is_market_recap_and_tolerates_v1_labels():
    """join() carries the v2 field `is_market_recap` (None for v1 labels without it) and skips unlabeled items."""
    from types import SimpleNamespace as NS
    base = dict(relevance=0.8, direction_brl="neutro", confidence=0.9, topic="cambio", horizon="curto",
                rationale="r")
    v2 = NS(news_id="a", label=NS(**base, is_market_recap=True), numbers_grounded=True, from_cache=True)
    v1 = NS(news_id="b", label=NS(**base), numbers_grounded=True, from_cache=False)
    golden = [{"news_id": "a", "title": "x"}, {"news_id": "b", "title": "y"}, {"news_id": "c", "title": "z"}]
    rows = ev.join(golden, [v2, v1])
    assert [r["news_id"] for r in rows] == ["a", "b"]
    assert [r["pred_is_market_recap"] for r in rows] == [True, None]
    assert rows[0]["pred_direction_brl"] == "neutro" and rows[0]["title"] == "x"


def test_eval_outputs_have_no_secrets():
    """The committed eval reports never carry an API key (Gemini keys start with 'AIza') or a key parameter."""
    import re
    for f in sorted((PROJECT_ROOT / "eval" / "results").glob("llm_eval_*.*")):
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}|api_?key=|x-goog-api-key", text, re.IGNORECASE), f.name
