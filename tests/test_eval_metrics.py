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
