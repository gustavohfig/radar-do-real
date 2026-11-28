"""Cheap title rules that drop obvious noise BEFORE the LLM (no request is spent on it).

The news ingestion (Phase 4) searches by keyword, so "Powell" brings NBA players and obituaries and "CDS" brings the
Portuguese party CDS-PP. These rules only drop what is clearly unrelated to USD/BRL; anything ambiguous still goes
to the LLM, which can give it low relevance. The ingestion keeps everything in bronze (immutable): the filter only
decides what is sent for classification. Calibrated on bronze.news of 2026-11-27 (1,121 of 1,217 "Powell" titles
had no Fed/market context).
"""

from __future__ import annotations

import re

# "Powell" is noise unless the title has some Fed / market context...
_POWELL_RE = re.compile(r"\bPowell\b", re.IGNORECASE)
_POWELL_CONTEXT_RE = re.compile(
    r"\b(Fed|FOMC|Federal Reserve|Jerome|Jay|BC americano|banco central|juros|rates?|chair(?:man)?|presidente do"
    r"|inflation|infla[cç][aã]o|Trump|Bessent|Hassett|Warsh|Kudlow|monet\w*|econom\w*|d[oó]lar|dollar|mercados?"
    r"|markets?|Treasur\w*|Wall Street|bolsas?|Ibovespa|yields?|rate cut|corte|hike|Senate|Senado|testimony"
    r"|discurso|speech|Jackson Hole)\b", re.IGNORECASE)
# ...and these homonyms are noise even when a market word shows up (e.g. "Powell Industries (POWL) stock").
_POWELL_HOMONYM_RE = re.compile(
    r"\b(Powell Industries|POWL|Powell Jobs|Lake Powell|Powell County|Powell Funeral|Glen Powell|Norman Powell"
    r"|Dwight Powell|Dina Powell|Powell McCormick|Colin Powell)\b", re.IGNORECASE)
# "CDS" (case-sensitive) is the credit default swap only with some credit/market context; otherwise it is the
# Portuguese party CDS-PP (most of the hits) or a Brazilian city abbreviation
_CDS_RE = re.compile(r"\bCDS\b")
_CDS_CONTEXT_RE = re.compile(r"\b(pontos|bps|basis points|risco|calote|default|swaps?|cr[eé]dito|credit|prote[cç][aã]o"
                             r"|protection|spreads?|juros|investidores|soberano|sovereign|brasileiro)\b"
                             r"|\bCDS (?:do|de) Brasil\b", re.IGNORECASE)
_CDS_DISC_RE = re.compile(r"\bCDs\b")  # case-sensitive: plural of compact disc
_OBITUARY_RE = re.compile(r"\bobituar(?:y|ies)\b|\bobitu[aá]rios?\b|\bfuneral (?:home|service|directors?)\b"
                          r"|\bnota de falecimento\b|\bvoto de pesar\b|\bmorre aos \d+ anos\b", re.IGNORECASE)


def noise_reason(title: str | None) -> str | None:
    """Why a title is noise or None if it may matter.

    Reasons: 'obituary', 'powell_homonym', 'cds_pp' (CDS outside a credit context) and 'compact_disc'.
    """
    if not title:
        return None
    if _OBITUARY_RE.search(title):
        return "obituary"
    if _POWELL_RE.search(title) and (_POWELL_HOMONYM_RE.search(title) or not _POWELL_CONTEXT_RE.search(title)):
        return "powell_homonym"
    if (_CDS_RE.search(title) and not _CDS_CONTEXT_RE.search(title)) or "CDS-PP" in title:
        return "cds_pp"
    if _CDS_DISC_RE.search(title):
        return "compact_disc"
    return None


def is_noise(title: str | None) -> bool:
    """True if the title should not be sent to the LLM (see noise_reason)."""
    return noise_reason(title) is not None
