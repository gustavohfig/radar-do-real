"""Grounding of the daily explanation: numbers, dates, drivers, news ids, probability and the template (no LLM)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from enrichment.explain import (
    ExplanationOut,
    build_payload,
    format_value,
    pt_num,
    template_explanation,
    ungrounded_numbers,
    validate_explanation,
)

CAVEAT = "Isto é uma estimativa. No teste de 02/01/2012 a 25/11/2026 (3731 dias), acertou 50,7% das vezes."


def make_pred(**over) -> dict:
    pred = {"as_of_date": date(2026, 11, 26), "target_date": date(2026, 11, 27), "horizon": 1, "prob_up": 0.4748,
            "base_rate_train": 0.4995, "ptax_sell": 5.7446, "model_version": "lgbm_x",
            "contributions": [{"feature": "fx_ret_1d", "value": -0.023722, "contrib": -0.0776},
                              {"feature": "real_rate_exante", "value": 8.5995, "contrib": -0.0373},
                              {"feature": "fx_dist_ma21", "value": 0.022064, "contrib": 0.0258},
                              {"feature": "dgs10", "value": 4.12, "contrib": -0.0145},
                              {"feature": "vix", "value": 26.36, "contrib": 0.001}]}
    pred.update(over)
    return pred


def news_frame(n: int = 1, title: str = "Dólar cai a R$ 5,74 com inflação de 0,39%") -> pd.DataFrame:
    return pd.DataFrame([{"news_id": f"realid{i}", "title": title, "publisher": "X",
                          "feature_date": pd.Timestamp("2026-11-26"), "direction_brl": "fortalece_real",
                          "topic": "fiscal_br"} for i in range(n)])


@pytest.fixture
def payload() -> dict:
    return build_payload(make_pred(), news_frame(), CAVEAT)[0]


def good_answer(**over) -> ExplanationOut:
    d = {"headline": "Dólar deve cair amanhã: 52,5% de chance de queda",
         "explanation": "O modelo vê 47,5% de chance de alta do dólar para 27/11/2026. A queda de 2,37% na véspera "
                        "pesa para baixo. O juro real de 8,60% ao ano também. Notícia: dólar a R$ 5,74.",
         "drivers": [{"feature": "fx_ret_1d", "valor": "-2,37%", "efeito": "queda"},
                     {"feature": "real_rate_exante", "valor": "8,60% ao ano", "efeito": "queda"},
                     {"feature": "fx_dist_ma21", "valor": "+2,21%", "efeito": "alta"}],
         "news_refs": ["n1"], "caveat": CAVEAT}
    d.update(over)
    return ExplanationOut(**d)


def test_payload_has_no_real_ids_and_top4_drivers(payload) -> None:
    payload2, id_map = build_payload(make_pred(), news_frame(), CAVEAT)
    assert id_map == {"n1": "realid0"} and "realid0" not in str(payload2)
    assert [f["feature"] for f in payload["fatores"]] == ["fx_ret_1d", "real_rate_exante", "fx_dist_ma21", "dgs10"]
    assert payload["fatores"][0]["valor"] == "-2,37%" and payload["fatores"][0]["efeito"] == "queda"
    assert payload["probabilidade_alta"] == "47,5%" and payload["probabilidade_queda"] == "52,5%"


def test_good_answer_is_accepted(payload) -> None:
    assert validate_explanation(good_answer(), payload) == []


@pytest.mark.parametrize("text", ["R$ 5,60", "5.60", "1.234,56", "3.731,5", "12%", "0,5%"])
def test_invented_numbers_are_rejected(payload, text) -> None:
    assert ungrounded_numbers(f"O dólar vai a {text} amanhã.", payload)


@pytest.mark.parametrize("text", ["47,5%", "47.5%", "2,4%", "2,37%", "R$ 5,7446", "R$ 5,74", "3731", "3.731",
                                  "26/11/2026", "27/11", "0,39%"])
def test_payload_numbers_and_roundings_are_accepted(payload, text) -> None:
    assert ungrounded_numbers(f"Valor {text}.", payload) == []


def test_rounding_to_integer_is_rejected() -> None:
    pl = build_payload(make_pred(), news_frame(0), "Aviso sem números.")[0]
    assert ungrounded_numbers("caiu 2,4%", pl) == []
    assert ungrounded_numbers("caiu 2%", pl) == ["2"]


def test_date_parts_are_not_integer_facts(payload) -> None:
    """Day/month/year of payload dates only ground dates: 02/01/2012 in the caveat must not ground '2%'."""
    assert ungrounded_numbers("caiu 2%", payload) == ["2"]
    assert ungrounded_numbers("em 2012", payload) == ["2012"]
    assert ungrounded_numbers("de 02/01/2012 a 25/11/2026", payload) == []


@pytest.mark.parametrize("text", ["30/11", "28/11/2026", "26/11/2025", "26/12"])
def test_dates_not_in_payload_are_rejected(payload, text) -> None:
    assert ungrounded_numbers(f"Para {text}.", payload)


def test_numbers_in_news_titles_are_facts_but_ids_are_not(payload) -> None:
    assert ungrounded_numbers("inflação de 0,39%", payload) == []
    from enrichment.explain import payload_facts
    nums, _ = payload_facts({"noticias": [{"id": "n987", "titulo": "sem algarismo"}], "fatores": [{"feature": "dgs10"}]})
    assert nums == set()                                   # digits of ids / technical names are not facts


@pytest.mark.parametrize("text, ok", [
    ("variação de +2,37%", False),      # payload says -2,37%
    ("variação de -2,37%", True),
    ("variação de −2,37%", True),  # U+2212 minus
    ("variação de 2,37%", True),        # no explicit sign: magnitude only
    ("distância de -2,21%", False),     # payload says +2,21%
    ("distância de +2,2%", True),       # signed rounding
])
def test_explicit_sign_must_match(payload, text, ok) -> None:
    assert (ungrounded_numbers(text, payload) == []) is ok


@pytest.mark.parametrize("text", ["o fator fx_dist_ma63 pesou", "a notícia n7 diz", "reunião do G20 e do G7",
                                  "o IPCA15 subiu"])
def test_digits_of_technical_names_ids_and_acronyms_are_not_numbers(payload, text) -> None:
    assert ungrounded_numbers(text, payload) == []


def test_driver_errors(payload) -> None:
    base = good_answer().model_dump()
    swapped = dict(base, drivers=[{"feature": "fx_ret_1d", "valor": "8,60% ao ano", "efeito": "queda"},
                                  {"feature": "real_rate_exante", "valor": "-2,37%", "efeito": "queda"},
                                  {"feature": "fx_dist_ma21", "valor": "+2,21%", "efeito": "queda"}])
    errs = validate_explanation(ExplanationOut(**swapped), payload)
    assert sum("valor" in e for e in errs) == 2 and sum("efeito" in e for e in errs) == 1
    outside = dict(base, drivers=base["drivers"][:2] + [{"feature": "vix", "valor": "26,36", "efeito": "alta"}])
    errs = validate_explanation(ExplanationOut(**outside), payload)
    assert any("não está em 'fatores'" in e for e in errs) and any("pelo menos 3" in e for e in errs)
    repeated = dict(base, drivers=base["drivers"][:2] + [{"feature": "Variação do dólar (PTAX) no último dia útil",
                                                         "valor": "-2,37%", "efeito": "queda"}])
    errs = validate_explanation(ExplanationOut(**repeated), payload)
    assert any("repetido" in e for e in errs)


def test_news_refs_outside_payload_rejected(payload) -> None:
    errs = validate_explanation(good_answer(news_refs=["n1", "n9"]), payload)
    assert any("n9" in e for e in errs)


def test_repeated_news_refs_are_rejected(payload) -> None:
    assert any("repetidos" in e for e in validate_explanation(good_answer(news_refs=["n1", "n1"]), payload))


def test_probability_must_be_cited(payload) -> None:
    ans = good_answer(headline="Dólar deve cair amanhã segundo o modelo",
                      explanation="O modelo vê queda do dólar para 27/11/2026. A queda de 2,37% na véspera pesa.")
    assert any("probabilidade" in e for e in validate_explanation(ans, payload))


def test_template_passes_its_own_validation_with_and_without_news() -> None:
    for news in (news_frame(0), news_frame(5)):
        for h, p in ((1, 0.4748), (5, 0.61)):
            pl = build_payload(make_pred(horizon=h, prob_up=p), news, CAVEAT)[0]
            out = template_explanation(pl)
            assert validate_explanation(out, pl) == [], (h, p, len(news))
            assert out.caveat == CAVEAT


def test_template_with_long_titles_still_grounded() -> None:
    """Template truncates the explanation at 1000 chars; a cut inside a number/date must not break grounding."""
    title = "Dólar fecha a R$ 5,7446 em 26/11/2026 após IPCA de 0,39% e Selic de 15,25%; " * 3
    pl = build_payload(make_pred(), news_frame(3, title=title[:300]), CAVEAT)[0]
    out = template_explanation(pl)
    assert len(out.explanation) <= 1000
    assert validate_explanation(out, pl) == []


def test_formatting_helpers() -> None:
    assert pt_num(-0.0001, 2) == "0,00" and pt_num(1234.5, 2) == "1234,50"
    assert format_value("fx_ret_1d", -0.023722) == "-2,37%"
    assert format_value("day_of_week", 4) == "quinta-feira"
    assert format_value("vix", float("nan")) == "sem dado"


# --------------------------------------------------------------------------- probability side and snake_case
def _side(payload, headline, explanation=None):
    ans = good_answer(headline=headline,
                      explanation=explanation or "O fator Variação do dólar (PTAX) no último dia útil, de -2,37%, "
                                                 "puxa para baixo; o juro real de 8,60% ao ano também.")
    return [e for e in validate_explanation(ans, payload) if "probabilidade" in e or "associa" in e]


@pytest.mark.parametrize("headline, ok", [
    ("Dólar deve cair: 52,5% de chance de queda", True),
    ("Dólar: 47,5% de chance de alta, mas o modelo prevê queda", True),
    ("Chance de alta de 47,5% para o dólar amanhã", True),
    ("Dólar tem 52,5% de chance de alta amanhã", False),        # down-probability tied to 'alta'
    ("Dólar tem 47,5% de chance de queda amanhã", False),
    ("Modelo vê 52,5% de chance para o dólar amanhã", False),    # side not said
    ("Dólar deve subir amanhã segundo o modelo", False),         # probability not cited
])
def test_probability_side(payload, headline, ok) -> None:
    assert (_side(payload, headline) == []) is ok, _side(payload, headline)


def test_probability_side_colon_style_is_accepted(payload) -> None:
    """':' does not split the clause: 'Dólar em queda: 52,5% de chance' keeps its direction word."""
    assert _side(payload, "Dólar em queda: 52,5% de chance amanhã") == []
    assert _side(payload, "Dólar em alta: 52,5% de chance amanhã")      # wrong side is still caught


def test_probability_fifty_fifty_has_no_side() -> None:
    pl = build_payload(make_pred(prob_up=0.5), news_frame(0), CAVEAT)[0]
    assert pl["probabilidade_alta"] == pl["probabilidade_queda"] == "50,0%"
    ok = good_answer(headline="Dólar: 50,0% de chance, empate", explanation="O modelo fica em 50,0% para "
                     "27/11/2026; a variação de -2,37% e o juro real de 8,60% ao ano pesam.")
    assert not [e for e in validate_explanation(ok, pl) if "probabilidade" in e]
    t = template_explanation(pl)
    assert validate_explanation(t, pl) == []


@pytest.mark.parametrize("text, bad", [
    ("A probabilidade_queda de 52,5% indica queda do dólar", True),
    ("O fator fx_ret_1d pesou; há 52,5% de chance de queda", True),
    ("Há 52,5% de chance de queda do dólar, segundo o modelo de 1 dia útil", False),
    ("Há 52,5% de chance de queda; o real-dólar oscilou e o e-mail do BC saiu", False),
])
def test_snake_case_in_text_is_rejected_without_false_positives(payload, text, bad) -> None:
    errs = [e for e in validate_explanation(good_answer(headline=text), payload) if "nomes técnicos" in e]
    assert bool(errs) is bad


def test_unknown_feature_label_has_no_underscore() -> None:
    from enrichment.explain import feature_label
    assert feature_label("novo_indicador_x") == "novo indicador x"
    pred = make_pred(contributions=[{"feature": f"nova_feat_{i}", "value": 1.0, "contrib": 0.1 - i / 100}
                                    for i in range(4)])
    pl = build_payload(pred, news_frame(0), CAVEAT)[0]
    assert validate_explanation(template_explanation(pl), pl) == []


def test_template_never_cuts_titles_inside_numbers() -> None:
    from enrichment.explain import FEATURE_LABELS
    labs = sorted(FEATURE_LABELS, key=lambda k: -len(FEATURE_LABELS[k][0]))[:4]
    pred = make_pred(contributions=[{"feature": f, "value": 0.0123, "contrib": 0.1 - i / 100}
                                    for i, f in enumerate(labs)])
    for L in (100, 150, 250, 424):
        title = ("Dólar fecha a R$ 5,7446 em 26/11/2026 após IPCA de 0,39% " * 10)[:L]
        pl = build_payload(pred, news_frame(3, title=title), CAVEAT)[0]
        out = template_explanation(pl)
        assert len(out.explanation) <= 1000 and validate_explanation(out, pl) == [], L
        assert set(out.news_refs) <= {"n1", "n2", "n3"}
        import re
        quoted = re.findall(r'"([^"]*)"', out.explanation)
        assert len(quoted) == len(out.news_refs)                  # one whole title per cited news
        assert all(len(q) <= 121 for q in quoted)                 # <= 120 chars (+ ellipsis)
        assert all(q.endswith("…") or q == " ".join(title.split()) for q in quoted)
        if L > 120:
            assert quoted and all(q.endswith("…") for q in quoted)


# --------------------------------------------------------------------------- 8.1: dates written out, '?', uppercase
@pytest.mark.parametrize("text, ok", [
    ("para 27 de novembro", True),
    ("para 27 de novembro de 2026", True),
    ("desde 2 de janeiro de 2012", True),            # caveat date
    ("para 26 de Novembro", True),                   # month capitalised
    ("para 28 de novembro", False),
    ("para 27 de novembro de 2025", False),
    ("para 1º de dezembro", False),                  # not in this payload
    ("em 2026", False),                              # a year alone is not a fact
    ("27 de novembro ou 27/11/2026", True),
])
def test_dates_written_out(payload, text, ok) -> None:
    assert (ungrounded_numbers(text, payload) == []) is ok, ungrounded_numbers(text, payload)


def test_ordinal_first_of_month() -> None:
    pl = build_payload(make_pred(target_date=date(2026, 12, 1)), news_frame(0), CAVEAT)[0]
    for t in ("para 1º de dezembro", "para 1° de dezembro", "para 1 de dezembro de 2026", "para 01/12"):
        assert ungrounded_numbers(t, pl) == [], t
    assert ungrounded_numbers("para 2 de dezembro", pl)


@pytest.mark.parametrize("headline, ok", [
    ("Queda? Não: 47,5% de alta para o dólar", True),
    ("Alta? Não: 52,5% de queda para o dólar", True),
    ("Queda? Sim: 52,5% de chance", False),          # '?' splits: no direction word in the clause of 52,5%
    ("Alta? Não: 52,5% de alta", False),
])
def test_question_mark_and_colon_clauses(payload, headline, ok) -> None:
    assert (_side(payload, headline) == []) is ok, _side(payload, headline)


@pytest.mark.parametrize("text", ["FX_RET_1D pesou; há 52,5% de chance de queda",
                                  "A Probabilidade_Queda é 52,5% de queda"])
def test_snake_case_uppercase_rejected(payload, text) -> None:
    assert [e for e in validate_explanation(good_answer(headline=text), payload) if "nomes técnicos" in e]
