"""Grounded PT-BR explanation of a daily forecast (Phase 8).

Flow for one prediction (see ml/README_daily.md):
1. `build_payload`: the ONLY facts the LLM sees, as JSON with pre-formatted PT-BR values: the forecast, the
   probability, the base rate, the top model drivers (SHAP contributions, real feature value and direction), the
   recent labelled news AVAILABLE at the as-of date (1 business-day lag) and a fixed uncertainty warning.
2. Cache by sha256(payload | model | prompt version | prompt sha): same input, no new call.
3. LLM (Gemini free tier, Ollama fallback) with a JSON schema; the answer is validated with Pydantic and by
   `validate_explanation` (every number and date in the text exists in the payload, drivers and values copied
   from the payload, news ids from the payload, probability cited).
4. One retry with the validation errors; then a deterministic TEMPLATE explanation (there is always one).
5. Stored in DuckDB `forecast.explanations`, key (as_of_date, horizon, prompt_version).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from enrichment.cache import CallRecord, LabelCache
from enrichment.classifier import BudgetExhausted, ProviderFailed, ProviderSlot
from enrichment.config import PROMPTS_DIR
from enrichment.db import duckdb_connect, table_exists
from enrichment.providers import (
    FatalError,
    ProviderError,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    TransientError,
)
from enrichment.ratelimit import backoff_delay
from enrichment.schema import _inline_refs

logger = logging.getLogger("enrichment.explain")

PROMPT_VERSION = "explain_v1"
EXPLANATIONS_TABLE = "forecast.explanations"
N_DRIVERS = 4
NEWS_MIN_CONFIDENCE = 0.7     # eval classify_v1: 40% accuracy below 0.7, 88.6-100% above
NEWS_MIN_RELEVANCE = 0.7      # "high" relevance only
NEWS_WINDOW_BDAYS = 5         # news whose feature date is in the last 5 business days up to as_of
NEWS_MAX_ITEMS = 5
NEWS_LAG_BDAYS = 1            # closing headlines describe the day itself (see ml/news.py)
METRICS_PATH = Path(__file__).resolve().parents[1] / "data" / "ml" / "metrics_latest.json"

# --------------------------------------------------------------------------- feature labels (PT-BR)
# kind: ret_pct (log return / fraction -> %), pct, pct_aa, pp (percentage points), bps, level, points, dow, count
FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "day_of_week": ("Dia da semana", "dow"),
    "fx_ret_1d": ("Variação do dólar (PTAX) no último dia útil", "ret_pct"),
    "fx_ret_5d": ("Variação do dólar (PTAX) em 5 dias úteis", "ret_pct"),
    "fx_ret_21d": ("Variação do dólar (PTAX) em cerca de 1 mês", "ret_pct"),
    "fx_vol_21d": ("Volatilidade do dólar no último mês (anualizada)", "ret_pct"),
    "fx_dist_ma21": ("Distância do dólar para a sua média do último mês", "ret_pct"),
    "fx_dist_ma63": ("Distância do dólar para a sua média dos últimos 3 meses", "ret_pct"),
    "fx_spread_bps": ("Diferença entre a PTAX de compra e a de venda", "bps"),
    "selic_target": ("Meta da Selic", "pct_aa"),
    "selic_eff_aa": ("Selic efetiva", "pct_aa"),
    "cdi_aa": ("CDI", "pct_aa"),
    "dff": ("Juros básicos dos EUA (Fed Funds)", "pct_aa"),
    "dgs2": ("Juros do título de 2 anos dos EUA", "pct_aa"),
    "dgs10": ("Juros do título de 10 anos dos EUA", "pct_aa"),
    "us_slope_10y_2y": ("Inclinação dos juros dos EUA (10 anos menos 2 anos)", "pp"),
    "diff_selic_dff": ("Diferença de juros Brasil–EUA (Selic menos Fed Funds)", "pp"),
    "diff_cdi_dff": ("Diferença de juros Brasil–EUA (CDI menos Fed Funds)", "pp"),
    "diff_selic_dgs2": ("Diferença entre a Selic e os juros de 2 anos dos EUA", "pp"),
    "dtwexbgs_ret_5obs": ("Variação do dólar contra uma cesta de moedas (índice do Fed)", "ret_pct"),
    "dxy_ice_ret_1d": ("Variação do dólar global (índice DXY) no último dia", "ret_pct"),
    "dxy_ice_ret_5d": ("Variação do dólar global (índice DXY) em 5 dias", "ret_pct"),
    "vix": ("Índice de medo da bolsa americana (VIX)", "level"),
    "vix_chg_5d": ("Variação do VIX em 5 dias", "points"),
    "brent_ret_1d": ("Variação do petróleo Brent (último dado publicado)", "ret_pct"),
    "brent_ret_5d": ("Variação do petróleo Brent em 5 observações", "ret_pct"),
    "ibov_ret_1d": ("Variação do Ibovespa no último pregão", "ret_pct"),
    "ibov_ret_5d": ("Variação do Ibovespa em 5 pregões", "ret_pct"),
    "ewz_ret_1d": ("Variação das ações brasileiras em Nova York (EWZ) no último pregão", "ret_pct"),
    "ewz_ret_5d": ("Variação das ações brasileiras em Nova York (EWZ) em 5 pregões", "ret_pct"),
    "focus_fx_eoy_gap": ("Distância entre o dólar previsto pelo Focus para o fim do ano e o dólar atual", "ret_pct"),
    "focus_fx_month_gap": ("Distância entre o dólar previsto pelo Focus para o fim do mês e o dólar atual", "ret_pct"),
    "focus_selic_eoy_median": ("Selic esperada para o fim do ano (Focus)", "pct_aa"),
    "focus_ipca_eoy_median": ("Inflação esperada para o ano (Focus)", "pct"),
    "real_rate_exante": ("Juro real esperado (Selic menos a inflação esperada)", "pct_aa"),
    "ipca_mom_pct": ("Inflação (IPCA) do último mês divulgado", "pct"),
    "ipca_12m_pct": ("Inflação (IPCA) acumulada em 12 meses", "pct"),
    "news_n_relevant": ("Número de notícias relevantes", "count"),
    "news_dir_mean": ("Tom médio das notícias (+ pressiona o dólar para cima)", "level"),
    "news_dir_weighted": ("Tom ponderado das notícias (+ pressiona o dólar para cima)", "level"),
    "news_share_weaken": ("Parcela das notícias que enfraquecem o real", "ret_pct"),
}
WEEKDAYS = {1: "segunda-feira", 2: "terça-feira", 3: "quarta-feira", 4: "quinta-feira", 5: "sexta-feira",
            6: "sábado", 7: "domingo"}
NEWS_DIRECTION = {"enfraquece_real": "enfraquece o real (dólar para cima)",
                  "fortalece_real": "fortalece o real (dólar para baixo)", "neutro": "neutra"}


def pt_num(x: float, decimals: int = 2, sign: bool = False) -> str:
    """PT-BR number without thousands separator (avoids the 5.000 vs 5000 ambiguity): 1234.5 -> '1234,50'."""
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)  # no "-0,00"
    return f"{q:{'+' if sign and q != 0 else ''}f}".replace(".", ",")


def pt_date(d: date | str | pd.Timestamp) -> str:
    return pd.Timestamp(d).strftime("%d/%m/%Y")


def feature_label(feature: str) -> str:
    """PT-BR label; an unknown feature gets its name without underscores (never a snake_case token in the text)."""
    return FEATURE_LABELS.get(feature, (feature.replace("_", " "), "level"))[0]


def format_value(feature: str, value: float | None) -> str:
    """Human-readable value of a feature (the exact string the LLM must copy)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "sem dado"
    kind = FEATURE_LABELS.get(feature, (feature, "level"))[1]
    if kind == "ret_pct":
        return f"{pt_num(value * 100, 2, sign=True)}%"
    if kind == "pct":
        return f"{pt_num(value, 2)}%"
    if kind == "pct_aa":
        return f"{pt_num(value, 2)}% ao ano"
    if kind == "pp":
        return f"{pt_num(value, 2)} pontos percentuais"
    if kind == "bps":
        return f"{pt_num(value, 2)} pontos-base"
    if kind == "points":
        return f"{pt_num(value, 2, sign=True)} pontos"
    if kind == "dow":
        return WEEKDAYS.get(int(value), str(int(value)))
    if kind == "count":
        return str(int(value))
    return pt_num(value, 2)


# --------------------------------------------------------------------------- news available at as_of
NEWS_SQL = """
SELECT l.news_id, n.title, n.publisher, n.published_at_utc, n.published_precision,
       l.relevance, l.direction_brl, l.confidence, l.topic
FROM enrichment.news_labels AS l JOIN bronze.news AS n USING (news_id)
WHERE l.prompt_version = ? AND l.confidence >= ? AND l.relevance >= ?
  AND n.published_at_utc < CAST(? AS TIMESTAMP) + INTERVAL 3 DAY
"""


def filter_available_news(news: pd.DataFrame, business_days: Iterable, as_of: date,
                          window_bdays: int = NEWS_WINDOW_BDAYS, max_items: int = NEWS_MAX_ITEMS,
                          lag_bdays: int = NEWS_LAG_BDAYS) -> pd.DataFrame:
    """News usable at the PTAX of `as_of`: feature date (ml.news rule + lag) in the last `window_bdays` days.

    `business_days` must be the gold dates up to `as_of` (later news map to NaT and are dropped).
    """
    from ml.news import assign_feature_date  # same timing rule as the ML features

    if news.empty:
        return news.assign(feature_date=pd.Series(dtype="datetime64[ns]"))
    days = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(list(business_days))).unique()))
    as_of_ts = pd.Timestamp(as_of)
    days = days[days <= as_of_ts]
    if len(days) == 0:
        return news.iloc[0:0].assign(feature_date=pd.Series(dtype="datetime64[ns]"))
    start = days[max(0, len(days) - window_bdays)]
    out = news.assign(feature_date=assign_feature_date(news, pd.Series(days), lag_bdays))
    out = out.loc[out["feature_date"].notna() & (out["feature_date"] <= as_of_ts) & (out["feature_date"] >= start)]
    out = out.assign(_score=out["relevance"] * out["confidence"])
    out = out.sort_values(["_score", "feature_date", "news_id"], ascending=[False, False, True])
    return out.head(max_items).drop(columns="_score").reset_index(drop=True)


def load_available_news(db_path: Path, as_of: date, business_days: Iterable,
                        prompt_version: str = "classify_v1") -> pd.DataFrame:
    """Labelled news (confidence/relevance >= 0.7) available at `as_of` (short read-only connection)."""
    with duckdb_connect(db_path, read_only=True) as con:
        if not (table_exists(con, "enrichment.news_labels") and table_exists(con, "bronze.news")):
            return pd.DataFrame()
        news = con.execute(NEWS_SQL, [prompt_version, NEWS_MIN_CONFIDENCE, NEWS_MIN_RELEVANCE,
                                      pd.Timestamp(as_of).to_pydatetime()]).df()
    return filter_available_news(news, business_days, as_of)


# --------------------------------------------------------------------------- caveat (Phase 7 result)
BASELINE_LABELS = {  # lay description of each Phase 7 baseline (ml/baselines.py)
    "random_walk": "o palpite fixo de 50% (cara ou coroa)",
    "base_rate": "repetir sempre a frequência histórica de alta",
    "momentum_1d": "repetir a direção do último dia",
    "momentum_5d": "repetir a direção dos últimos 5 dias",
    "logistic": "uma regressão logística simples",
}


def caveat_text(horizon: int, metrics_path: Path = METRICS_PATH) -> str:
    """Fixed uncertainty warning, with the real out-of-sample result of the Phase 7 backtest when available."""
    base = ("Isto é uma estimativa de probabilidade, não uma certeza nem uma recomendação de investimento.")
    try:
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        e = m["horizons"][str(horizon)]["windows"]["expanding"]
        acc = e["metrics"]["models"]["lightgbm"]["accuracy"]
        n, first, last = e["metrics"]["n_test"], e["metrics"]["test_first"], e["metrics"]["test_last"]
        best = next(k for k, v in e["vs_baselines"]["log_loss"].items() if v["is_best_baseline"])
        ll = e["vs_baselines"]["log_loss"][best]
        wins = ll["diff_ci95"][0] > 0 and ll["p_value_one_sided"] < 0.05
        loses = ll["diff_ci95"][1] < 0
    except (OSError, KeyError, StopIteration, ValueError, TypeError):
        return base + " O modelo ainda não foi comparado com uma referência simples, então trate o número com cautela."
    ref = BASELINE_LABELS.get(best, "a melhor referência simples")
    verdict = ("e superou com folga" if wins else
               "e ficou pior, nas probabilidades, que" if loses else "e não superou com folga")
    return (f"{base} No teste histórico de {pt_date(first)} a {pt_date(last)} ({n} dias), o modelo acertou a direção "
            f"em {pt_num(acc * 100, 1)}% das vezes {verdict} a melhor referência simples: {ref}.")


# --------------------------------------------------------------------------- payload
def build_payload(pred: dict, news: pd.DataFrame, caveat: str, n_drivers: int = N_DRIVERS) -> tuple[dict, dict]:
    """(payload sent to the LLM, short news id -> real news_id). `pred` is a row of forecast.daily_predictions."""
    p = float(pred["prob_up"])
    contribs = [c for c in pred["contributions"] if c["feature"] != "__bias__"]
    contribs = sorted(contribs, key=lambda c: (-abs(c["contrib"]), c["feature"]))
    total = sum(abs(c["contrib"]) for c in contribs) or 1.0
    drivers = []
    for c in contribs[:n_drivers]:
        drivers.append({
            "feature": c["feature"], "rotulo": feature_label(c["feature"]),
            "valor": format_value(c["feature"], c["value"]),
            "efeito": "alta" if c["contrib"] > 0 else "queda",
            "peso_no_modelo": f"{pt_num(abs(c['contrib']) / total * 100, 0)}%",
        })
    id_map: dict[str, str] = {}
    items = []
    for i, row in enumerate(news.itertuples(index=False), start=1):
        sid = f"n{i}"
        id_map[sid] = row.news_id
        items.append({"id": sid, "titulo": row.title, "fonte": row.publisher if isinstance(row.publisher, str) else "",
                      "data_de_uso": pt_date(row.feature_date),
                      "efeito_no_real": NEWS_DIRECTION.get(row.direction_brl, row.direction_brl),
                      "tema": row.topic})
    h = int(pred["horizon"])
    payload = {
        "data_referencia": pt_date(pred["as_of_date"]),
        "data_alvo": pt_date(pred["target_date"]),
        "horizonte_dias_uteis": h,
        "ptax_venda_referencia": f"R$ {pt_num(pred['ptax_sell'], 4)}" if pred.get("ptax_sell") is not None else "sem dado",
        "previsao": "alta do dólar" if p > 0.5 else "queda do dólar",
        "probabilidade_alta": f"{pt_num(p * 100, 1)}%",
        "probabilidade_queda": f"{pt_num((1 - p) * 100, 1)}%",
        "taxa_historica_de_alta": f"{pt_num(float(pred['base_rate_train']) * 100, 1)}%",
        "fatores": drivers,
        "noticias": items,
        "aviso_incerteza": caveat,
    }
    return payload, id_map


def payload_sha(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- output schema
class DriverOut(BaseModel):
    feature: str = Field(min_length=1)
    valor: str = Field(min_length=1)
    efeito: Literal["alta", "queda"]


class ExplanationOut(BaseModel):
    headline: str = Field(min_length=10, max_length=160)
    explanation: str = Field(min_length=40, max_length=1000)
    drivers: list[DriverOut] = Field(min_length=1, max_length=5)
    news_refs: list[str] = Field(default_factory=list, max_length=NEWS_MAX_ITEMS)
    caveat: str = Field(min_length=1, max_length=600)


def explanation_json_schema() -> dict[str, Any]:
    return _inline_refs(ExplanationOut.model_json_schema())


# --------------------------------------------------------------------------- grounding
_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
MONTHS_PT = {"janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4, "maio": 5, "junho": 6, "julho": 7,
             "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12}
# "26 de novembro", "1º de dezembro", "26 de novembro de 2026": a date written out; the year only counts as part of it
_LONG_DATE_RE = re.compile(r"\b(\d{1,2})(?:º|°|o)?\s+de\s+(" + "|".join(MONTHS_PT) + r")(?:\s+de\s+(\d{4}))?\b",
                           re.IGNORECASE)
# optional explicit sign (+, -, U+2212) right before the digits; a number never starts inside a word
_NUM_RE = re.compile(r"(?<![\w.,])([+\-\u2212]?)(\d+(?:[.,]\d+)*)")
# technical names and short ids cited in the text ("fx_dist_ma63", "n1"): their digits are not numbers
_TECH_RE = re.compile(r"\b\w*_\w*\d+\w*\b|\bn\d+\b")
_MINUS = ("-", "\u2212")
_SKIP_KEYS = {"id", "feature"}  # ids and technical names: digits there are not facts


def _interpretations(token: str) -> list[tuple[Decimal, int]]:
    """Possible (value, decimals) of a number token: '5,74' / '5.74' / '1.234,5' / '18,400'."""
    has_dot, has_comma = "." in token, "," in token
    out: list[tuple[Decimal, int]] = []

    def add(s: str) -> None:
        d = Decimal(s)
        out.append((d, len(s.split(".")[1]) if "." in s else 0))

    if not has_dot and not has_comma:
        add(token)
    elif has_dot and has_comma:
        dec = "," if token.rfind(",") > token.rfind(".") else "."
        th = "." if dec == "," else ","
        add(token.replace(th, "").replace(dec, "."))
    else:
        sep = "." if has_dot else ","
        parts = token.split(sep)
        if len(parts) == 2:
            add(token.replace(sep, "."))                     # decimal separator
        if all(len(p) == 3 for p in parts[1:]):
            add(token.replace(sep, ""))                      # thousands separator
    return out


def _walk_strings(node: Any, key: str | None = None) -> Iterable[str]:
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk_strings(v, k)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_strings(v, key)
    elif key not in _SKIP_KEYS and isinstance(node, (str, int, float)) and not isinstance(node, bool):
        yield str(node)


def _signed_tokens(text: str) -> list[tuple[str, str]]:
    """(sign, digits) of every number in `text`, after removing dates (numeric and written out), technical names
    and short ids."""
    return _NUM_RE.findall(_TECH_RE.sub(" ", _DATE_RE.sub(" ", _LONG_DATE_RE.sub(" ", text))))


def _dates_in(text: str) -> list[tuple[str, int, int, int | None]]:
    """(matched text, day, month, year or None) of every date in `text`: dd/mm[/aa[aa]] and "26 de novembro [de
    2026]". A 2-digit year is read as 20xx."""
    out: list[tuple[str, int, int, int | None]] = []
    for m in _LONG_DATE_RE.finditer(text):
        out.append((m.group(0), int(m.group(1)), MONTHS_PT[m.group(2).lower()],
                    int(m.group(3)) if m.group(3) else None))
    for m in _DATE_RE.finditer(_LONG_DATE_RE.sub(" ", text)):
        yr = int(m.group(3)) if m.group(3) else None
        if yr is not None and yr < 100:
            yr += 2000
        out.append((m.group(0), int(m.group(1)), int(m.group(2)), yr))
    return out


def payload_facts(payload: dict) -> tuple[set[tuple[Decimal, int]], set[tuple[int, int, int | None]]]:
    """Signed numbers (value, decimals) and dates (day, month, year) present in the payload.

    Day, month and year of a date are only dates: they never become integer facts (02/01/2012 must not ground '2%').
    """
    nums: set[tuple[Decimal, int]] = set()
    dates: set[tuple[int, int, int | None]] = set()
    for s in _walk_strings(payload):
        for _, d, mo, yr in _dates_in(s):
            dates |= {(d, mo, yr), (d, mo, None)}
        for sign, tok in _signed_tokens(s):
            nums.update((-v if sign in _MINUS else v, dv) for v, dv in _interpretations(tok))
    return nums, dates


def _matches(c: Decimal, d: int, facts: set[tuple[Decimal, int]], signed: bool = False) -> bool:
    """A cited number matches a payload number if equal, or the payload number rounded to the cited decimals
    (rounding to an integer only for integer payload numbers). With an explicit sign in the text (`signed`) the
    sign must match too (payload "-2,37%" does not ground "+2,37%"); without it only the magnitude is compared."""
    for v, dv in facts:
        cc = c
        if not signed:
            v, cc = abs(v), abs(c)
        if d >= dv:
            if v == cc:
                return True
        elif d >= 1 and v.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP) == cc:
            return True
    return False


def ungrounded_numbers(text: str, payload: dict,
                       facts: tuple[set, set] | None = None) -> list[str]:
    """Numbers and dates cited in `text` that do not exist in the payload."""
    nums, dates = facts or payload_facts(payload)
    bad: list[str] = []
    for raw, d, mo, yr in _dates_in(text):  # "26/11", "26/11/2026", "26 de novembro (de 2026)"
        if (d, mo, yr) not in dates:
            bad.append(raw)
    for sign, tok in _signed_tokens(text):
        neg = sign in _MINUS
        if not any(_matches(-c if neg else c, d, nums, signed=bool(sign)) for c, d in _interpretations(tok)):
            bad.append(f"{sign}{tok}")
    return bad


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


def validate_explanation(out: ExplanationOut, payload: dict) -> list[str]:
    """Grounding checks; an empty list means the explanation is accepted."""
    errors: list[str] = []
    facts = payload_facts(payload)
    for name in ("headline", "explanation", "caveat"):
        bad = ungrounded_numbers(getattr(out, name), payload, facts)
        if bad:
            errors.append(f"{name}: números ou datas que não existem no JSON: {sorted(set(bad))}")
    by_feat = {f["feature"]: f for f in payload["fatores"]}
    by_label = {_norm(f["rotulo"]): f for f in payload["fatores"]}
    seen = set()
    for i, d in enumerate(out.drivers):
        ref = by_feat.get(d.feature) or by_label.get(_norm(d.feature))
        if ref is None:
            errors.append(f"drivers[{i}].feature {d.feature!r} não está em 'fatores'")
            continue
        if ref["feature"] in seen:
            errors.append(f"drivers[{i}].feature {d.feature!r} repetido")
        seen.add(ref["feature"])
        if _norm(d.valor) != _norm(ref["valor"]):
            errors.append(f"drivers[{i}].valor {d.valor!r} difere do JSON ({ref['valor']!r})")
        if d.efeito != ref["efeito"]:
            errors.append(f"drivers[{i}].efeito {d.efeito!r} difere do JSON ({ref['efeito']!r})")
    need = min(3, len(payload["fatores"]))
    if len(seen) < need:
        errors.append(f"drivers: são necessários pelo menos {need} fatores do JSON")
    ids = {n["id"] for n in payload["noticias"]}
    bad_ids = [r for r in out.news_refs if r not in ids]
    if bad_ids:
        errors.append(f"news_refs com ids que não estão no JSON: {bad_ids}")
    dup = sorted({r for r in out.news_refs if out.news_refs.count(r) > 1})
    if dup:
        errors.append(f"news_refs repetidos: {dup}")
    errors += probability_side_errors([out.headline, out.explanation], payload)
    for name in ("headline", "explanation"):
        keys = sorted(set(_SNAKE_RE.findall(getattr(out, name))))
        if keys:
            errors.append(f"{name}: nomes técnicos ou de campos do JSON no texto: {keys}")
    return errors


_SNAKE_RE = re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b")  # "probabilidade_queda", "fx_ret_1d", "FX_RET_1D"


_UP_RE = re.compile(r"\b(alta|altas|subir|suba|subida|sobe|para cima)\b", re.IGNORECASE)
_DOWN_RE = re.compile(r"\b(queda|quedas|cair|caia|cai|recuo|recuar|baixa|para baixo)\b", re.IGNORECASE)


def _clauses(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence/clause; separators inside numbers (5,74 / 5.74) do not split.

    ':' does not split either: in "Dólar em queda: 52,5% de chance" the colon introduces the number of the same
    statement, so the direction word before it belongs to the probability after it."""
    spans, start = [], 0
    for m in re.finditer(r"[.!?;](?=\s|$)", text):
        spans.append((start, m.end()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def probability_side_errors(texts: list[str], payload: dict) -> list[str]:
    """The probability must be cited, and each cited one on its own side: the up-probability nearest to an
    'alta' word and the down-probability nearest to a 'queda' word, inside the same sentence/clause."""
    p_up, p_down = payload["probabilidade_alta"], payload["probabilidade_queda"]
    if p_up == p_down:  # 50,0%: there is no side to check
        return [] if any(p_up in t for t in texts) else [f"a probabilidade ({p_up}) não foi citada"]
    found, errors = False, []
    for text in texts:  # headline and explanation are checked separately (the headline has no final period)
        f, e = _side_errors_one(text, p_up, p_down)
        found, errors = found or f, errors + e
    if not found:
        errors.append(f"a probabilidade ({p_up} de alta ou {p_down} de queda) não foi citada")
    return errors


def _side_errors_one(text: str, p_up: str, p_down: str) -> tuple[bool, list[str]]:
    found, errors = False, []
    for prob, side, other in ((p_up, "alta", "queda"), (p_down, "queda", "alta")):
        for m in re.finditer(re.escape(prob).replace("%", r"\s?%"), text):
            found = True
            s0, s1 = next((a, b) for a, b in _clauses(text) if a <= m.start() < b)
            words = [(w.start(), w.end(), "alta") for w in _UP_RE.finditer(text, s0, s1)] + \
                    [(w.start(), w.end(), "queda") for w in _DOWN_RE.finditer(text, s0, s1)]
            if not words:
                errors.append(f"a probabilidade {prob} aparece sem dizer se é de alta ou de queda")
                continue
            dist = lambda w: m.start() - w[1] if w[1] <= m.start() else w[0] - m.end()  # noqa: E731
            if min(words, key=dist)[2] != side:
                errors.append(f"{prob} é a probabilidade de {side}, mas o texto a associa a {other}")
    return found, errors


def parse_answer(text: str) -> tuple[ExplanationOut | None, list[str]]:
    try:
        return ExplanationOut.model_validate_json(text), []
    except ValidationError as exc:
        return None, [f"JSON inválido para o schema: {e['loc']}: {e['msg']}" for e in exc.errors()[:5]]


# --------------------------------------------------------------------------- template (no LLM)
def template_explanation(payload: dict) -> ExplanationOut:
    """Deterministic explanation built only from the payload (fallback; always grounded)."""
    alta = payload["previsao"].startswith("alta")
    prob = payload["probabilidade_alta"] if alta else payload["probabilidade_queda"]
    word = "alta" if alta else "queda"
    h = payload["horizonte_dias_uteis"]
    hd = "no próximo dia útil" if h == 1 else f"em {h} dias úteis"
    headline = f"Dólar: modelo indica {word} {hd} ({prob} de chance)"
    drivers = payload["fatores"]
    parts = [f"{d['rotulo']} ({d['valor']}, puxa o dólar para {'cima' if d['efeito'] == 'alta' else 'baixo'})"
             for d in drivers]
    s1 = (f"Para {payload['data_alvo']}, o modelo estima {prob} de chance de {word} do dólar frente ao real, "
          f"a partir da PTAX de {payload['data_referencia']} ({payload['ptax_venda_referencia']}).")
    s2 = f"Historicamente, a frequência de períodos de alta foi de {payload['taxa_historica_de_alta']}."
    while True:  # never cut the text: drop drivers from the sentence until the base fits
        s3 = ("Os fatores que mais pesaram foram: " + "; ".join(parts) + ".") if parts else ""
        base = " ".join(x for x in (s1, s2, s3) if x)
        if len(base) <= TEMPLATE_MAX_CHARS - 120 or not parts:
            break
        parts = parts[:-1]
    s4, refs = "Não há notícias recentes classificadas com confiança suficiente para este dia.", []
    if payload["noticias"]:
        titles: list[str] = []
        for n in payload["noticias"][:3]:  # whole (shortened) titles only, while the text fits
            cand = titles + [f"\"{_short_title(n['titulo'])}\""]
            if len(base) + 1 + len(f"Notícias recentes no radar: {'; '.join(cand)}.") > TEMPLATE_MAX_CHARS:
                break
            titles, refs = cand, refs + [n["id"]]
        if titles:
            s4 = f"Notícias recentes no radar: {'; '.join(titles)}."
    text = f"{base} {s4}" if len(base) + 1 + len(s4) <= TEMPLATE_MAX_CHARS else base
    return ExplanationOut(
        headline=headline, explanation=text,
        drivers=[DriverOut(feature=d["feature"], valor=d["valor"], efeito=d["efeito"]) for d in drivers[:5]],
        news_refs=refs, caveat=payload["aviso_incerteza"])


TEMPLATE_MAX_CHARS = 1000      # = ExplanationOut.explanation max_length
TITLE_MAX_CHARS = 120


def _short_title(title: str, limit: int = TITLE_MAX_CHARS) -> str:
    """Title cut at a word boundary, so a number or a date is never split."""
    title = " ".join(title.split()).replace('"', "'")
    if len(title) <= limit:
        return title
    return title[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"


# --------------------------------------------------------------------------- cache (SQLite, next to the labels)
_CACHE_DDL = """
CREATE TABLE IF NOT EXISTS explain_cache (
    cache_key      TEXT PRIMARY KEY,
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    output_json    TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);
"""


class ExplainCache:
    """Validated LLM answers by sha256(payload | model | prompt_version | prompt_sha)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=30)) as con, con:
            con.executescript(_CACHE_DDL)

    @staticmethod
    def key(p_sha: str, model: str, prompt_version: str, prompt_sha: str) -> str:
        return hashlib.sha256(f"{p_sha}|{model}|{prompt_version}|{prompt_sha}".encode("utf-8")).hexdigest()

    def get(self, key: str) -> ExplanationOut | None:
        with closing(sqlite3.connect(self.path, timeout=30)) as con:
            row = con.execute("SELECT output_json FROM explain_cache WHERE cache_key = ?", (key,)).fetchone()
        return ExplanationOut.model_validate_json(row[0]) if row else None

    def put(self, key: str, provider: str, model: str, prompt_version: str, out: ExplanationOut) -> None:
        with closing(sqlite3.connect(self.path, timeout=30)) as con, con:
            con.execute("INSERT OR IGNORE INTO explain_cache VALUES (?, ?, ?, ?, ?, ?)",
                        (key, provider, model, prompt_version, out.model_dump_json(),
                         datetime.now(timezone.utc).isoformat(timespec="seconds")))


# --------------------------------------------------------------------------- explainer
@dataclass
class ExplanationResult:
    output: ExplanationOut
    provider: str            # gemini | ollama | template
    model: str
    grounded: bool
    fallback_used: bool
    from_cache: bool
    attempts: list[dict] = field(default_factory=list)   # [{provider, errors}] of rejected answers / failures
    llm_calls: int = 0


def load_explain_prompt(version: str = PROMPT_VERSION) -> tuple[str, str]:
    template = (PROMPTS_DIR / f"{version}.txt").read_text(encoding="utf-8")
    if "{payload_json}" not in template:
        raise ValueError(f"prompt {version} has no {{payload_json}} placeholder")
    return template, hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def render_prompt(template: str, payload: dict, errors: list[str] | None = None) -> str:
    prompt = template.replace("{payload_json}", json.dumps(payload, ensure_ascii=False, indent=1))
    if errors:
        prompt += ("\n\nSua resposta anterior foi REJEITADA pela validação pelos motivos abaixo. Corrija e responda "
                   "de novo, usando só os números do JSON:\n- " + "\n- ".join(errors))
    return prompt


class Explainer:
    """Provider chain + cache + local limits; one `explain()` per prediction. Never raises on LLM problems."""

    def __init__(self, slots: list[ProviderSlot], call_log: LabelCache, cache: ExplainCache,
                 template: str, prompt_sha: str, prompt_version: str = PROMPT_VERSION,
                 max_calls: int = 4, max_attempts: int = 3, backoff_base_s: float = 2.0,
                 backoff_max_s: float = 60.0, sleep: Callable[[float], None] = time.sleep) -> None:
        self.slots, self.call_log, self.cache = slots, call_log, cache
        self.template, self.prompt_sha, self.prompt_version = template, prompt_sha, prompt_version
        self.max_calls, self.max_attempts = max_calls, max(1, max_attempts)
        self.backoff_base_s, self.backoff_max_s, self._sleep = backoff_base_s, backoff_max_s, sleep
        self.calls_made = 0
        self.schema = explanation_json_schema()

    def _log(self, slot: ProviderSlot, resp: Any, latency: float, status: str) -> None:
        p = slot.provider
        self.call_log.log_call(CallRecord(p.name, p.model, self.prompt_version, 1,
                                          getattr(resp, "prompt_tokens", None), getattr(resp, "output_tokens", None),
                                          getattr(resp, "total_tokens", None), latency, status))
        logger.info("LLM call provider=%s model=%s status=%s tokens(in/out/total)=%s/%s/%s %.1fs", p.name, p.model,
                    status, getattr(resp, "prompt_tokens", None), getattr(resp, "output_tokens", None),
                    getattr(resp, "total_tokens", None), latency)

    def _call(self, slot: ProviderSlot, prompt: str) -> str:
        """One logical request (budget, run cap, RPM limiter, retries on 429/5xx)."""
        p = slot.provider
        p.check_available()
        if self.call_log.quota_exhausted_today(p.name):
            raise QuotaExhausted("daily quota already exhausted earlier today (Pacific day); not calling again")
        for attempt in range(1, self.max_attempts + 1):
            if self.calls_made >= self.max_calls:
                raise BudgetExhausted(f"run cap of {self.max_calls} LLM requests reached")
            used = self.call_log.calls_today(p.name)
            if used >= slot.daily_budget:
                raise BudgetExhausted(f"daily budget of {slot.daily_budget} requests reached ({used} used)")
            slot.limiter.acquire()
            self.calls_made += 1
            t0 = time.monotonic()
            try:
                resp = p.generate_json(prompt, self.schema)
            except (RateLimited, TransientError) as exc:
                self._log(slot, None, time.monotonic() - t0, f"error:{exc.kind}")
                if attempt == self.max_attempts:
                    raise ProviderFailed(f"{self.max_attempts} attempts failed, last: {exc}") from None
                delay = backoff_delay(attempt, self.backoff_base_s, self.backoff_max_s,
                                      getattr(exc, "retry_after_s", None))
                logger.warning("%s %s (attempt %d/%d); retrying in %.1fs", p.name, exc.kind, attempt,
                               self.max_attempts, delay)
                self._sleep(delay)
                continue
            except ProviderError as exc:
                self._log(slot, None, time.monotonic() - t0, f"error:{exc.kind}")
                raise
            self._log(slot, resp, time.monotonic() - t0, "ok")
            return resp.text
        raise AssertionError("unreachable")

    def explain(self, payload: dict) -> ExplanationResult:
        """Cached answer, else LLM (validated, 1 retry with the errors), else the deterministic template."""
        p_sha = payload_sha(payload)
        caveat = payload["aviso_incerteza"]
        for slot in self.slots:
            hit = self.cache.get(ExplainCache.key(p_sha, slot.provider.model, self.prompt_version, self.prompt_sha))
            if hit is not None and not validate_explanation(hit, payload):
                return ExplanationResult(hit, slot.provider.name, slot.provider.model, True, False, True)
        attempts: list[dict] = []
        calls_before = self.calls_made
        for slot in self.slots:
            errors: list[str] | None = None
            for round_ in (1, 2):
                try:
                    text = self._call(slot, render_prompt(self.template, payload, errors))
                except (QuotaExhausted, ProviderFailed, FatalError, ProviderUnavailable) as exc:
                    attempts.append({"provider": slot.provider.name, "error": f"{exc.kind}: {exc}"})
                    logger.warning("Provider %s unusable for the explanation (%s)", slot.provider.name, exc.kind)
                    break
                out, errors = parse_answer(text)
                if out is not None:
                    errors = validate_explanation(out, payload)
                if not errors:
                    if _norm(out.caveat) != _norm(caveat):
                        logger.info("LLM paraphrased the fixed caveat; replacing it with the fixed text")
                    out = out.model_copy(update={"caveat": caveat})
                    self.cache.put(ExplainCache.key(p_sha, slot.provider.model, self.prompt_version, self.prompt_sha),
                                   slot.provider.name, slot.provider.model, self.prompt_version, out)
                    return ExplanationResult(out, slot.provider.name, slot.provider.model, True, False, False,
                                             attempts, self.calls_made - calls_before)
                attempts.append({"provider": slot.provider.name, "round": round_, "errors": errors})
                logger.warning("Explanation rejected by validation (round %d): %s", round_, errors)
            else:
                break  # two invalid answers: go to the template (do not try the next provider)
        out = template_explanation(payload)
        grounded = not validate_explanation(out, payload)
        if not grounded:  # should never happen; surfaced in the stored row
            logger.error("Template explanation failed its own validation: %s", validate_explanation(out, payload))
        return ExplanationResult(out, "template", "template", grounded, True, False, attempts,
                                 self.calls_made - calls_before)


# --------------------------------------------------------------------------- storage
EXPLAIN_DDL = f"""
CREATE SCHEMA IF NOT EXISTS forecast;
CREATE TABLE IF NOT EXISTS {EXPLANATIONS_TABLE} (
    as_of_date        DATE      NOT NULL,
    horizon           INTEGER   NOT NULL,
    prompt_version    VARCHAR   NOT NULL,
    prompt_sha        VARCHAR   NOT NULL,
    model_version     VARCHAR   NOT NULL,  -- forecast.daily_predictions.model_version explained
    payload_sha       VARCHAR   NOT NULL,  -- sha256 of the payload: same payload -> row kept, no call
    payload_json      VARCHAR   NOT NULL,  -- exactly what the LLM saw (short news ids)
    headline          VARCHAR   NOT NULL,
    explanation       VARCHAR   NOT NULL,
    drivers_json      VARCHAR   NOT NULL,
    news_refs_json    VARCHAR   NOT NULL,  -- real bronze.news.news_id values
    caveat            VARCHAR   NOT NULL,
    provider          VARCHAR   NOT NULL,  -- gemini | ollama | template
    model             VARCHAR   NOT NULL,
    grounded          BOOLEAN   NOT NULL,
    fallback_used     BOOLEAN   NOT NULL,
    from_cache        BOOLEAN   NOT NULL,
    llm_calls         INTEGER   NOT NULL,
    attempts_json     VARCHAR   NOT NULL,  -- rejected answers / provider failures
    created_at_utc    TIMESTAMP NOT NULL,
    PRIMARY KEY (as_of_date, horizon, prompt_version)
);
"""


def _ddl(con) -> None:
    for stmt in (s.strip() for s in EXPLAIN_DDL.split(";")):
        if stmt:
            con.execute(stmt).fetchall()


def stored_payload_sha(db_path: Path, as_of: date, horizon: int, prompt_version: str = PROMPT_VERSION) -> str | None:
    """payload_sha of the stored explanation for this key (None if absent)."""
    if not db_path.exists():
        return None
    with duckdb_connect(db_path, read_only=True) as con:
        if not table_exists(con, EXPLANATIONS_TABLE):
            return None
        row = con.execute(f"SELECT payload_sha FROM {EXPLANATIONS_TABLE} WHERE as_of_date = ? AND horizon = ? "
                          "AND prompt_version = ?", [as_of, horizon, prompt_version]).fetchall()
    return row[0][0] if row else None


def stored_explanation_state(db_path: Path, as_of: date, horizon: int, prompt_version: str = PROMPT_VERSION,
                             prompt_sha: str | None = None) -> tuple[str | None, bool]:
    """(payload_sha, retry_llm) of the stored explanation. `retry_llm` is True when the stored text is a template
    that came from a provider problem (quota, budget, unavailable, network) and not from two rejected answers:
    the next run with the same payload must try the LLM again instead of keeping the template forever. It is also
    True when `prompt_sha` is given and differs from the stored one (the prompt text changed). Only the LAST
    attempt decides: a rejection followed by a provider failure is retried too."""
    if not db_path.exists():
        return None, False
    with duckdb_connect(db_path, read_only=True) as con:
        if not table_exists(con, EXPLANATIONS_TABLE):
            return None, False
        rows = con.execute(f"SELECT payload_sha, fallback_used, attempts_json, prompt_sha FROM {EXPLANATIONS_TABLE} "
                           "WHERE as_of_date = ? AND horizon = ? AND prompt_version = ?",
                           [as_of, horizon, prompt_version]).fetchall()
    if not rows:
        return None, False
    sha, fallback, attempts, stored_prompt_sha = rows[0]
    tried = json.loads(attempts or "[]")
    # The template is kept only when the LLM had its full chance: the LAST attempt was a rejected answer. If it was
    # a provider failure (e.g. round 1 rejected, round 2 hit the quota), the second round never happened: retry.
    rejected = bool(tried) and "errors" in tried[-1]
    prompt_changed = prompt_sha is not None and prompt_sha != stored_prompt_sha
    return sha, (bool(fallback) and not rejected) or prompt_changed


def save_explanation(db_path: Path, pred: dict, payload: dict, id_map: dict[str, str], res: ExplanationResult,
                     prompt_sha: str, prompt_version: str = PROMPT_VERSION) -> int:
    """Upsert the explanation of (as_of_date, horizon, prompt_version); returns rows written (0 or 1)."""
    o = res.output
    row = [pd.Timestamp(pred["as_of_date"]).date(), int(pred["horizon"]), prompt_version, prompt_sha,
           pred["model_version"], payload_sha(payload), json.dumps(payload, ensure_ascii=False, sort_keys=True),
           o.headline, o.explanation, json.dumps([d.model_dump() for d in o.drivers], ensure_ascii=False),
           json.dumps([id_map[r] for r in o.news_refs if r in id_map]), o.caveat, res.provider, res.model,
           res.grounded, res.fallback_used, res.from_cache, res.llm_calls,
           json.dumps(res.attempts, ensure_ascii=False), datetime.now(timezone.utc).replace(tzinfo=None)]
    with duckdb_connect(db_path, read_only=False) as con:
        _ddl(con)
        con.execute(f"INSERT OR REPLACE INTO {EXPLANATIONS_TABLE} VALUES ({', '.join('?' * len(row))})",
                    row).fetchall()
    return 1
