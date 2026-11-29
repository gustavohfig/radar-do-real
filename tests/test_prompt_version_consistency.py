"""The classifier's active prompt version and every reader of enrichment.news_labels must agree.

Background (review of the classify_v2 eval, 28/11/2026): enrichment.Settings.prompt_version decides which version
NEW labels get, but explain.load_available_news and ml.news.load_labelled_news default to a hardcoded
"classify_v1" and their callers (ml/daily.py, ml/backtest.py) pass nothing. Switching the default (or setting
LLM_PROMPT_VERSION) would silently starve the daily explanation and the ML news features of new labels.
These tests turn that silent break into a red test. No network, no database.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from enrichment import explain
from enrichment.config import Settings
from ml import news as ml_news

ROOT = Path(__file__).resolve().parents[1]
READERS = {
    "enrichment.explain.load_available_news": explain.load_available_news,
    "ml.news.load_labelled_news": ml_news.load_labelled_news,
}


def _default_prompt_version(fn) -> str:
    return inspect.signature(fn).parameters["prompt_version"].default


def _active_default(monkeypatch) -> str:
    monkeypatch.delenv("LLM_PROMPT_VERSION", raising=False)
    return Settings().prompt_version


@pytest.mark.parametrize("name", sorted(READERS))
def test_readers_default_to_the_active_prompt_version(name, monkeypatch):
    """Fails when Settings' default version changes and a reader still hardcodes the old one."""
    assert _default_prompt_version(READERS[name]) == _active_default(monkeypatch), (
        f"{name} reads a different prompt version than the classifier writes: switch it to "
        "Settings().prompt_version (and backfill / recalibrate, see enrichment/README.md)")


def test_active_prompt_file_and_eval_exist(monkeypatch):
    """The active version has its prompt file and an eval report (the panel's score card points at it)."""
    v = _active_default(monkeypatch)
    assert (ROOT / "enrichment" / "prompts" / f"{v}.txt").is_file()
    assert (ROOT / "eval" / "results" / f"llm_eval_{v}.json").is_file()


def test_app_score_card_points_at_the_active_version(monkeypatch):
    """app/export.py DEFAULT_EVAL names the eval of the active version (read as text: no app import)."""
    src = (ROOT / "app" / "export.py").read_text(encoding="utf-8")
    m = re.search(r'DEFAULT_EVAL\s*=.*"llm_eval_([a-z0-9_]+)\.json"', src)
    assert m, "DEFAULT_EVAL not found in app/export.py"
    assert m.group(1) == _active_default(monkeypatch)


@pytest.mark.xfail(strict=True, reason="pending (enrichment/README.md, classify_v2): the readers ignore "
                                       "LLM_PROMPT_VERSION; remove the xfail when they read Settings()")
def test_readers_follow_llm_prompt_version_env(monkeypatch):
    monkeypatch.setenv("LLM_PROMPT_VERSION", "classify_v2")
    assert Settings().prompt_version == "classify_v2"
    assert all(_default_prompt_version(fn) == "classify_v2" for fn in READERS.values())
