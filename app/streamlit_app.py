"""Radar do Real — public dashboard (Streamlit), written for lay readers first.

Reads the small files written by `python -m app.export` (site_data/) from RADAR_DATA_URL (default: the `data`
branch on GitHub) and falls back to the local site_data/ folder. No database, no secrets.

Run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import io
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

logger = logging.getLogger("app.streamlit")

DEFAULT_DATA_URL = "https://raw.githubusercontent.com/gustavohfig/radar-do-real/data/site_data"
LOCAL_DIR = Path(__file__).resolve().parents[1] / "site_data"
SCHEMA_VERSION = 1
TTL_S = 30 * 60
HTTP_TIMEOUT_S = 8
HTTP_RETRIES = 2
FILES = ("meta.json", "latest.json", "backtest.json", "history.parquet", "ptax.parquet", "news.parquet")

ACCENT = "#2a78d6"     # single highlight colour (reference palette, slot 1)
NEUTRAL = "#8a8986"    # baselines / reference marks
HIT = "#1f8a4c"        # status: hit (always shipped with an icon + label)
MISS = "#d03b3b"       # status: miss
PENDING = "#9a9890"    # status: waiting for the outcome
# Up/down in text use the theme's :orange[] (▲ sobe) and :blue[] (▼ cai), never colour alone (app/.streamlit/config.toml).
LINE = NEUTRAL         # PTAX line: neutral, so the up/down and hit/miss marks carry the colour

TOPIC_PT = {"politica_monetaria_br": "Política monetária BR", "fiscal_br": "Fiscal BR", "politica_br": "Política BR",
            "fed_eua": "Fed / EUA", "macro_global": "Macro global", "commodities": "Commodities",
            "fluxo_cambial": "Fluxo cambial", "outro": "Outro"}
DIR_PT = {"fortalece_real": "fortalece o real (USD ↓)", "enfraquece_real": "enfraquece o real (USD ↑)",
          "neutro": "neutro"}
LOSS_PT = {"log_loss": "log loss", "brier": "Brier"}
VERDICT_PT = {"melhor": "melhor que o baseline", "pior": "pior que o baseline", "empate": "empate estatístico"}
STATUS = {"acertou": (HIT, "✔"), "errou": (MISS, "✘"), "aguardando": (PENDING, "…")}


# ---------------------------------------------------------------- data access

def data_url() -> str:
    """RADAR_DATA_URL from st.secrets or the environment, else the public `data` branch."""
    try:
        url = st.secrets.get("RADAR_DATA_URL")  # type: ignore[attr-defined]
    except Exception:  # no secrets.toml: fine
        url = None
    return (url or os.environ.get("RADAR_DATA_URL") or DEFAULT_DATA_URL).rstrip("/")


def _fetch(url: str, retries: int = HTTP_RETRIES) -> bytes:
    """GET with timeout and exponential backoff; a 404 (or a missing file:// path) fails at once."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "radar-do-real-dashboard"})
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
        except urllib.error.URLError as exc:
            if url.startswith("file:"):
                raise
            last = exc
        except (TimeoutError, OSError) as exc:
            last = exc
        if attempt + 1 < retries:
            time.sleep(0.5 * 2 ** attempt)
    raise last or RuntimeError("fetch failed")


@st.cache_data(ttl=TTL_S, show_spinner=False)
def remote_available(base_url: str) -> bool:
    """Probe meta.json once: if the remote is down, every file goes straight to the local folder (fail fast)."""
    if not base_url:
        return False
    try:
        _fetch(f"{base_url}/meta.json")
        return True
    except Exception as exc:
        logger.warning("remote data unavailable (%s); using local site_data/", type(exc).__name__)
        return False


@st.cache_data(ttl=TTL_S, show_spinner="Carregando os dados…")
def load_bytes(name: str, base_url: str, use_remote: bool) -> tuple[bytes | None, str]:
    """File bytes and their origin ('remoto' / 'local' / 'ausente')."""
    if use_remote:
        try:
            return _fetch(f"{base_url}/{name}"), "remoto"
        except Exception as exc:
            logger.warning("remote %s failed (%s); trying local", name, type(exc).__name__)
    path = LOCAL_DIR / name
    if path.exists():
        return path.read_bytes(), "local"
    return None, "ausente"


class Data:
    """All site_data files plus where each one came from."""

    def __init__(self) -> None:
        base = data_url()
        remote = remote_available(base)
        self.base = base
        self.origin: dict[str, str] = {}
        raw = {}
        for n in FILES:
            raw[n], self.origin[n] = load_bytes(n, base, remote)
        self.meta = self._json(raw["meta.json"])
        self.latest = self._json(raw["latest.json"])
        self.backtest = self._json(raw["backtest.json"])
        self.hist = self._parquet(raw["history.parquet"])
        self.ptax = self._parquet(raw["ptax.parquet"])
        self.news = self._parquet(raw["news.parquet"])

    @staticmethod
    def _json(b: bytes | None) -> dict | None:
        try:
            return json.loads(b.decode("utf-8")) if b else None
        except (ValueError, UnicodeDecodeError):
            return None

    @staticmethod
    def _parquet(b: bytes | None) -> pd.DataFrame:
        try:
            return pd.read_parquet(io.BytesIO(b)) if b else pd.DataFrame()
        except Exception:
            return pd.DataFrame()


# ---------------------------------------------------------------- formatting

def _missing(x: Any) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def pct(x: float | None, nd: int = 1) -> str:
    return "—" if _missing(x) else f"{100 * x:.{nd}f}%".replace(".", ",")


def num(x: float | None, nd: int = 3, sign: bool = False) -> str:
    return "—" if _missing(x) else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def br_date(s: Any) -> str:
    return "—" if _missing(s) else pd.Timestamp(s).strftime("%d/%m/%Y")


def _h_label(h: Any) -> str:
    return "1 dia útil" if str(h) == "1" else f"{h} dias úteis"


def ci(v: list | None, nd: int = 3) -> str:
    return "" if not v or _missing(v[0]) or _missing(v[1]) else f"[{num(v[0], nd)}; {num(v[1], nd)}]"


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|$<>~=:-])")


def plain(text: Any) -> str:
    """Escape Markdown/LaTeX/HTML so LLM or RSS text is shown literally (R$ 5,74 ... R$ 5,80 is not math)."""
    s = "" if _missing(text) else str(text)
    return _MD_SPECIAL.sub(r"\\\1", s.replace("\n", " "))


def _col(df: pd.DataFrame, name: str, default: Any) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


# ---------------------------------------------------------------- plain-language helpers

HELP = {  # one-line explanations used as tooltips (help=) and in the glossary
    "PTAX": "Cotação oficial do dólar calculada pelo Banco Central todo dia útil, por volta das 13h. "
            "É o valor que o modelo tenta prever.",
    "Dia útil": "Dia de semana que não é feriado nacional; nos fins de semana e feriados não há PTAX.",
    "Probabilidade": "Quanto o modelo aposta em cada lado. 50% = não sabe; 60% = leve preferência; "
                     "90% = muita certeza (aqui isso nunca acontece).",
    "Cara ou coroa (random walk)": "A referência mais simples: dizer sempre 50% de chance de alta e 50% de queda. "
                                   "Em finanças isso se chama random walk (passeio aleatório).",
    "Backtest": "Teste no passado: o modelo prevê cada dia de 2012 a 2026 usando só o que se sabia antes daquele "
                "dia, e depois confere quanto acertou.",
    "LightGBM": "O modelo de aprendizado de máquina usado aqui (árvores de decisão em sequência).",
    "Regressão logística": "Um modelo estatístico mais simples, usado como comparação.",
    "Taxa base": "Outra referência simples: repetir a frequência de altas do passado.",
    "Momentum": "Referência simples: apostar que o dólar repete a direção do último dia (ou da última semana).",
    "AUC": "Mede se o modelo põe os dias de alta acima dos de queda. 0,5 = sorte; 1 = perfeito.",
    "Log loss": "Nota da qualidade das probabilidades (menor é melhor). Chutar sempre 50% dá 0,693.",
    "Brier": "Outra nota das probabilidades (menor é melhor). Chutar sempre 50% dá 0,25.",
    "Sharpe": "Retorno de uma estratégia dividido pelo risco dela. Acima de ~0,5 já seria bom; perto de 0, nada.",
    "IC95": "Intervalo de confiança de 95%: a faixa onde o valor verdadeiro provavelmente está.",
    "Teste DM": "Teste de Diebold-Mariano: diz se a diferença entre dois modelos é real ou pode ser sorte.",
    "Fatores (SHAP)": "Quanto cada dado empurrou a probabilidade para cima ou para baixo nesta previsão.",
    "Focus": "Pesquisa semanal do Banco Central com as expectativas do mercado (dólar, juros, inflação).",
    "Selic": "A taxa básica de juros do Brasil, definida pelo Banco Central.",
    "CDI": "Taxa de juros entre bancos, muito próxima da Selic.",
    "Fed Funds": "A taxa básica de juros dos EUA.",
    "VIX": "O \"índice do medo\": mede o nervosismo da bolsa americana.",
    "Brent": "O preço de referência do petróleo no mundo.",
    "DXY": "Índice que mede a força do dólar contra outras moedas fortes.",
    "EWZ": "Fundo negociado em Nova York que reúne ações brasileiras.",
    "LLM": "Modelo de linguagem (IA que lê e escreve texto). Aqui é o Gemini, do Google, no plano grátis.",
    "Golden set": "Lista de manchetes classificadas à mão, usada como gabarito para medir a IA.",
    "Vazamento": "Usar sem querer uma informação do futuro no teste, o que faz o modelo parecer melhor do que é.",
    "Previsão ao vivo": "Gravada antes da PTAX que ela tenta prever. Só essas contam no placar.",
    "Previsão retroativa": "Gravada depois que a PTAX seguinte já tinha saído (por exemplo, ao testar a rotina). "
                           "Aparece à parte e não conta no placar.",
}

UP_WORD, DOWN_WORD = "SOBE", "CAI"


def _direction_md(up: bool) -> str:
    """Direction with a word + arrow + colour (never colour alone)."""
    return ":orange[**▲ " + UP_WORD + "**]" if up else ":blue[**▼ " + DOWN_WORD + "**]"


def _today_brt() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/Sao_Paulo").normalize().tz_localize(None)


def _when(hk: str, target: Any) -> str:
    return ("no próximo dia útil" if str(hk) == "1" else "em 5 dias úteis") + f" ({br_date(target)})"


def _headline_numbers(h: dict) -> tuple[bool, float] | None:
    p_up = h.get("prob_up")
    if _missing(p_up):
        return None
    up = bool(h.get("pred_up", p_up > 0.5))
    return up, (p_up if up else 1 - p_up)


def _trust_sentence(bt: dict | None) -> str:
    """One plain sentence about how much to trust the model, derived from backtest.json."""
    hs = (bt or {}).get("horizons") or {}
    if not bt or not bt.get("available") or not hs:
        return "Ainda não há resultado do teste histórico publicado."
    vs = {k: (v.get("vs_best") or {}).get("log_loss") or {} for k, v in hs.items()}
    first = hs[sorted(hs, key=int)[0]]
    years = f"{pd.Timestamp(first['test_first']).year} a {pd.Timestamp(first['test_last']).year}" \
        if first.get("test_first") and first.get("test_last") else "vários anos"
    better = [k for k, v in vs.items() if v.get("verdict") == "melhor"]
    if better:
        prazos = " e ".join("1 dia útil" if str(k) == "1" else f"{k} dias úteis" for k in sorted(better, key=int))
        refs = " / ".join(dict.fromkeys(_ref_name(vs[k].get("baseline_label")) for k in sorted(better, key=int)))
        return (f"No teste com dados de {years}, o modelo foi melhor que {refs} em pelo menos um prazo ({prazos}), "
                "com diferença estatisticamente significativa. Mesmo assim, é um experimento, não um conselho.")
    refs = " / ".join(dict.fromkeys(_ref_name(v.get("baseline_label")) for v in vs.values())) or "cara ou coroa"
    return (f"No teste com dados de {years}, o modelo **não foi melhor que {refs}**. "
            "Trate como curiosidade, não como conselho.")


def _ref_name(label: Any) -> str:
    """Lay name of the best baseline: the random walk is 'cara ou coroa'; others keep their label."""
    lab = re.sub(r"^\(\w\)\s*", "", "" if _missing(label) else str(label)).strip()
    if not lab or "random walk" in lab.lower():
        return "cara ou coroa"
    return f"a referência simples “{plain(lab)}”"


# ---------------------------------------------------------------- top of the page

def hero(latest: dict | None, bt: dict | None) -> None:
    st.title("Radar do Real")
    st.markdown("**O que é isto?** Um experimento que tenta prever se o dólar vai **subir ou cair** amanhã e "
                "daqui a 5 dias úteis, usando dados públicos e um pouco de inteligência artificial.")
    hs = sorted(((latest or {}).get("horizons") or {}).items(), key=lambda kv: int(kv[0]))
    parts = []
    for hk, h in hs:
        nums = _headline_numbers(h)
        if nums:
            up, prob = nums
            parts.append(f"{_direction_md(up)} {_when(hk, h.get('target_date'))}, com {pct(prob)} de chance")
    past = [h for _, h in hs if not _missing(h.get("target_date")) and pd.Timestamp(h["target_date"]) < _today_brt()]
    if parts and past:  # the newest forecast is older than its own target: say so instead of "today"
        st.markdown(f"**O que ele diz?** A previsão mais recente, com dados até {br_date(latest.get('as_of_date'))}, "
                    "dizia que o dólar " + " e ".join(parts).replace("▲ SOBE", "▲ SUBIRIA").replace("▼ CAI", "▼ CAIRIA")
                    + ". A próxima sai no fim do próximo dia útil.", help=HELP["Probabilidade"])
    elif parts:
        st.markdown("**O que ele diz hoje?** O dólar " + " e ".join(parts) + ".",
                    help=HELP["Probabilidade"])
    else:
        st.markdown("**O que ele diz hoje?** Ainda não há previsão publicada.")
    st.markdown("**Dá para confiar?** " + _trust_sentence(bt), help=HELP["Cara ou coroa (random walk)"])
    st.caption(":material/info: Projeto de portfólio de engenharia de dados. **Não é recomendação de investimento.**")
    with st.expander("Como ler este painel", icon=":material/menu_book:"):
        st.markdown(
            "- **O que quer dizer 53% de chance de cair?** Que, em 100 dias parecidos com hoje, o modelo espera "
            "algo como 53 quedas e 47 altas. É quase uma moeda: um palpite fraco, não uma certeza.\n"
            "- **Por que tudo fica perto de 50%?** Porque o dólar de um dia para o outro é muito difícil de prever. "
            "Um modelo honesto mostra essa incerteza em vez de inventar confiança. Desconfie de quem promete 80%.\n"
            "- **Ao vivo × retroativa.** Uma previsão *ao vivo* foi gravada antes da PTAX que ela tenta prever "
            "(a cotação oficial sai por volta das 13h). Uma *retroativa* foi gravada depois disso, por exemplo ao "
            "testar a rotina: aparece à parte e não conta no placar.\n"
            "- **Quando atualiza?** Nos dias úteis, normalmente à noite (horário de Brasília). O GitHub, que roda a "
            "rotina de graça, às vezes atrasa várias horas; por isso há tentativas extras pela madrugada e no "
            "começo da manhã, antes da cotação do dia seguinte. A previsão usa os "
            "dados até aquele dia e mira a PTAX do próximo dia útil (e a de 5 dias úteis depois).\n"
            "- **Os fatores** mostram o que mais empurrou a probabilidade para cima ou para baixo hoje. Eles "
            "explicam o palpite; não provam que o palpite está certo.\n"
            "- Termos técnicos têm um **?** ao lado, e há um glossário no fim da página.")


# ---------------------------------------------------------------- today's forecast

def section_today(latest: dict | None, bt: dict | None) -> None:
    st.subheader("A previsão de hoje", help=HELP["PTAX"])
    if not latest or not latest.get("horizons"):
        st.info("Ainda não há previsão publicada.")
        return
    st.caption(f"Com dados até {br_date(latest.get('as_of_date'))}, quando a PTAX de venda estava em R$ "
               f"{num(latest.get('ptax_sell'), 4)}. O alvo é a PTAX de venda do dia indicado em cada cartão.")
    hs = sorted(latest["horizons"].items(), key=lambda kv: int(kv[0]))
    stale = [h for _, h in hs if h.get("model_matches_backtest") is False]
    if stale:
        diff = stale[0].get("feature_diff") or {}
        parts = []
        if diff.get("extra"):
            parts.append("a mais: " + ", ".join(f"`{f}`" for f in diff["extra"]))
        if diff.get("missing"):
            parts.append("a menos: " + ", ".join(f"`{f}`" for f in diff["missing"]))
        detail = f" (features {'; '.join(parts)})" if parts else ""
        st.warning("O modelo destas previsões não é exatamente o avaliado no backtest oficial de "
                   f"{br_date((bt or {}).get('run_date'))}{detail}. O aviso de incerteza e a seção “O modelo "
                   "funciona?” descrevem o modelo do backtest. A diferença some quando o backtest e a previsão "
                   "diária usarem o mesmo conjunto de features.", icon=":material/history:")
    for col, (hk, h) in zip(st.columns(len(hs)), hs):
        with col, st.container(border=True):
            _forecast_card(hk, h)
    st.caption("“Explicação verificada”: o texto escrito pela IA passou por uma checagem automática. Todo número e "
               "toda data precisam existir nos dados do modelo, e os fatores citados precisam ser os que mais "
               "pesaram. Se a checagem falha, entra um texto automático montado só com os dados.")


def _target_passed(h: dict) -> bool:
    t = h.get("target_date")
    return not _missing(t) and pd.Timestamp(t) < _today_brt()


def _badges(h: dict) -> list[str]:
    out = []
    if h.get("is_retroactive"):
        out.append(":gray-badge[:material/history: previsão retroativa (não conta no placar)]")
    if _target_passed(h):
        out.append(":gray-badge[:material/event_busy: a data alvo já passou]")
    return out


def _factor_lines(drivers: list[dict]) -> str:
    """One plain sentence per factor: arrow + word + colour, the value today and its weight (no raw SHAP)."""
    out = []
    for d in drivers:
        up = d.get("efeito") == "alta"
        tag = ":orange[**▲ puxou para cima**]" if up else ":blue[**▼ puxou para baixo**]"
        weight = f" · peso {plain(d.get('weight'))}" if d.get("weight") else ""
        out.append(f"- {tag}: {plain(d.get('label') or d.get('feature'))} (hoje {plain(d.get('valor'))}){weight}")
    return "\n".join(out)


def _forecast_card(hk: str, h: dict) -> None:
    st.markdown(f"#### {'Próximo dia útil' if str(hk) == '1' else 'Em 5 dias úteis'} · {br_date(h.get('target_date'))}")
    for b in _badges(h):
        st.markdown(b)
    nums = _headline_numbers(h)
    if nums is None:
        st.metric("Chance", "—")
        st.caption("Probabilidade indisponível para este horizonte.")
    else:
        up, prob = nums
        p_up = float(h["prob_up"])
        word = _direction_md(up)
        if _target_passed(h):
            word = word.replace("▲ SOBE", "▲ SUBIRIA").replace("▼ CAI", "▼ CAIRIA")
        st.markdown(f"### O dólar {word}")
        st.metric(f"Chance de {'alta' if up else 'queda'}", pct(prob),
                  delta=num(100 * (prob - 0.5), 1) + " pontos acima de cara ou coroa (50%)",
                  delta_color="off", delta_arrow="off", help=HELP["Probabilidade"])
        st.progress(min(max(p_up, 0.0), 1.0), text=f"▲ alta {pct(p_up)} · ▼ queda {pct(1 - p_up)}")
    e = h.get("explanation")
    if not e:
        st.caption("Sem explicação gravada para este dia.")
        return
    who = html.escape(f"{e.get('provider') or '?'} · {e.get('model') or '?'}")
    if e.get("grounded") and not e.get("fallback_used"):
        st.markdown(f":green-badge[:material/verified: explicação verificada] <small>({who})</small>",
                    unsafe_allow_html=True)
    else:
        st.markdown(":gray-badge[:material/description: texto automático]"
                    " <small>(montado só com os dados, sem IA)</small>", unsafe_allow_html=True)
    st.markdown(f"**{plain(e.get('headline'))}**")
    with st.expander("Explicação completa da IA" if e.get("grounded") and not e.get("fallback_used")
                     else "Explicação completa"):
        st.markdown(plain(e.get("text")))
    drivers = e.get("drivers") or []
    if drivers:
        st.markdown("**O que mais pesou hoje**", help=HELP["Fatores (SHAP)"])
        st.markdown(_factor_lines(drivers))
        with st.expander("Detalhes dos fatores"):
            st.dataframe(pd.DataFrame([{"fator": d.get("label"), "valor hoje": d.get("valor"),
                                        "empurra o dólar para": d.get("efeito"), "peso": d.get("weight") or "—",
                                        "nome técnico": d.get("feature")} for d in drivers]),
                         hide_index=True, width="stretch")
            st.caption("Peso = parte de cada fator na soma das contribuições (SHAP) dos fatores mostrados. "
                       f"Modelo `{plain(h.get('model_version'))}`, treinado com {h.get('n_train') or '—'} dias até "
                       f"{br_date(h.get('train_last_date'))}. Regressão logística: P(alta) "
                       f"{pct(h.get('prob_up_logistic'))}; taxa base de altas no treino: "
                       f"{pct(h.get('base_rate_train'))}.")
    st.caption(f":material/warning: {plain(e.get('caveat'))}")


# ---------------------------------------------------------------- chart and live score

def _status(row: pd.Series) -> str:
    if not bool(row.get("resolved", False)):
        return "aguardando"
    return "acertou" if bool(row["hit"]) else "errou"


def _current(hist: pd.DataFrame) -> pd.DataFrame:
    """One row per day and horizon (the current model) with the status and the live/retroactive flag."""
    if hist.empty:
        return hist
    cur = hist[_col(hist, "is_current", True).astype(bool)].copy()
    cur["retro"] = _col(cur, "is_retroactive", False).fillna(False).astype(bool)
    cur["status"] = cur.apply(_status, axis=1) if len(cur) else pd.Series(dtype=str)
    return cur


def section_chart(ptax: pd.DataFrame, hist: pd.DataFrame) -> None:
    st.subheader("O dólar (PTAX) e as previsões", help=HELP["PTAX"])
    if ptax.empty:
        st.info("Série da PTAX indisponível.")
        return
    ptax = ptax.assign(date=pd.to_datetime(ptax["date"]))
    span = st.segmented_control("Período", ["3 meses", "1 ano", "3 anos"], default="3 meses",
                                key="span", label_visibility="collapsed") or "3 meses"
    months = {"3 meses": 3, "1 ano": 12, "3 anos": 36}[span]
    view = ptax[ptax["date"] >= ptax["date"].max() - pd.DateOffset(months=months)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["date"], y=view["ptax_sell"], mode="lines", name="PTAX venda",
                             line=dict(color=LINE, width=2),
                             hovertemplate="%{x|%d/%m/%Y}<br>R$ %{y:.4f}<extra></extra>"))
    cur = _current(hist)
    if not cur.empty:
        cur["as_of_date"] = pd.to_datetime(cur["as_of_date"])
        cur = cur.dropna(subset=["ptax_sell"])
        for h in sorted(cur["horizon"].unique()):
            shift = pd.Timedelta(hours=-10 if h == 1 else 10)  # h=1 and h=5 of the same day side by side
            for status, (color, icon) in STATUS.items():
                for retro in (False, True):
                    d = cur[(cur["horizon"] == h) & (cur["status"] == status) & (cur["retro"] == retro)]
                    if d.empty:
                        continue
                    base = ["triangle-up" if bool(u) else "triangle-down" for u in d["pred_up"]]
                    symbols = [s + "-open" if retro else s for s in base]
                    tag = " (retroativa)" if retro else ""
                    fig.add_trace(go.Scatter(
                        x=d["as_of_date"] + shift, y=d["ptax_sell"], mode="markers",
                        name=f"{'1 dia' if h == 1 else '5 dias'}, resultado: {icon} {status}{tag}",
                        marker=dict(size=15 if h == 1 else 11, color=color, symbol=symbols, opacity=0.95,
                                    line=dict(width=2 if retro else 1,
                                              color=color if retro else "rgba(128,128,128,0.6)")),
                        customdata=list(zip(d["as_of_date"].dt.strftime("%d/%m/%Y"),
                                            pd.to_datetime(d["target_date"]).dt.strftime("%d/%m/%Y"),
                                            d["prob_up"].map(pct), d["pred_label"])),
                        hovertemplate=(f"previsão de {'1 dia' if h == 1 else '5 dias'} feita com dados de "
                                       f"%{{customdata[0]}}{tag}<br>"
                                       "%{customdata[3]} · P(alta) %{customdata[2]}<br>alvo %{customdata[1]}<br>"
                                       f"{icon} {status}<extra></extra>")))
    fig.update_layout(height=380, margin=dict(l=8, r=8, t=8, b=8), hovermode="closest",
                      yaxis=dict(title="R$ por US$", tickformat=".2f"), xaxis=dict(title=None),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")
    st.caption("A linha é a cotação oficial do dólar. Cada triângulo é uma previsão, marcada no dia dos dados: "
               "**o formato é a direção prevista** (▲ previu alta, ▼ previu queda) e **a cor é o resultado** "
               "(verde ✔ acertou, vermelho ✘ errou, cinza … aguardando). Um ▼ vermelho quer dizer “previu queda e "
               "errou”, não “caiu”. Marcador maior = 1 dia, menor = 5 dias. Contorno vazado = previsão retroativa "
               "(gravada depois da PTAX seguinte à data dos dados), que não conta no placar.")


def _history_table(df: pd.DataFrame) -> pd.DataFrame:
    """Display copy with text cells, so missing values read '—' instead of None."""
    icon = {"acertou": "✔ acertou", "errou": "✘ errou", "aguardando": "… aguardando"}
    return pd.DataFrame({
        "feita com dados de": df["as_of_date"].map(br_date),
        "prazo": df["horizon"].map(_h_label),
        "alvo": df["target_date"].map(br_date),
        "previsão": df["pred_up"].map(lambda u: "▲ sobe" if bool(u) else "▼ cai"),
        "chance de alta": df["prob_up"].map(pct),
        "variação real": _col(df, "actual_ret", None).map(lambda x: pct(x, 2)),
        "resultado": df["status"].map(icon),
        "Brier modelo": _col(df, "brier_model", None).map(lambda x: num(x, 4)),
        "Brier taxa base": _col(df, "brier_base_rate", None).map(lambda x: num(x, 4)),
        "Brier 50%": _col(df, "brier_random_walk", None).map(lambda x: num(x, 4)),
        "gravada em (UTC)": pd.to_datetime(df["created_at_utc"]).dt.strftime("%d/%m/%Y %H:%M"),
    })


def section_history(hist: pd.DataFrame) -> None:
    st.subheader("Acertos ao vivo", help=HELP["Previsão ao vivo"])
    cur = _current(hist)
    if cur.empty:
        st.info("Ainda não há previsões gravadas.")
        return
    cur = cur.sort_values(["as_of_date", "horizon"], ascending=[False, True])
    live, retro = cur[~cur["retro"]], cur[cur["retro"]]
    res = live[live["status"] != "aguardando"]
    st.markdown("O placar só conta previsões **ao vivo**, gravadas antes de a cotação-alvo sair.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Previsões ao vivo resolvidas", f"{len(res)} de {len(live)}",
              help="Resolvida = a PTAX-alvo já saiu e dá para saber se acertou.")
    c2.metric("Acertos", f"{int(res['hit'].astype(bool).sum())}/{len(res)}" if len(res) else "—")
    if len(res):
        bm, bb = res["brier_model"].mean(), res["brier_base_rate"].mean()
        c3.metric("Nota Brier (menor é melhor)", num(bm, 4), delta=num(bm - bb, 4, sign=True) + " vs taxa base",
                  delta_color="inverse", help=HELP["Brier"])
    else:
        c3.metric("Nota Brier (menor é melhor)", "—", help=HELP["Brier"])
    if len(res) == 0:
        st.info("Ainda não há previsões ao vivo resolvidas. O placar começa a contar quando a primeira previsão "
                "gravada a tempo tiver o resultado conhecido.", icon=":material/hourglass_top:")
    elif len(res) < 30:
        st.warning(f"Com {len(res)} previsão(ões) ao vivo resolvida(s), este placar é só ilustrativo: um acerto a "
                   "mais ou a menos muda tudo. A avaliação séria é o teste histórico abaixo, com milhares de dias.",
                   icon=":material/info:")
    if not live.empty:
        st.dataframe(_history_table(live), hide_index=True, width="stretch")
    if not retro.empty:
        with st.expander(f"Previsões retroativas ({len(retro)}), fora do placar"):
            st.caption("Gravadas depois das 13h (horário de Brasília) do dia útil seguinte à data dos dados, quando "
                       "a PTAX que é o alvo de 1 dia já tinha saído (por exemplo, ao testar a rotina). O modelo só "
                       "usou dados até a data indicada, mas a previsão não foi publicada a tempo, então não entra no "
                       "placar nem no Brier.")
            st.dataframe(_history_table(retro), hide_index=True, width="stretch")


# ---------------------------------------------------------------- backtest

def _auc_chart(models: list[dict]) -> go.Figure | None:
    ms = [m for m in models if not _missing(m.get("roc_auc"))]
    if not ms:
        return None

    def err(m: dict, i: int) -> float:
        c = m.get("roc_auc_ci95")
        return 0.0 if not c or _missing(c[i]) else abs(c[i] - m["roc_auc"])

    fig = go.Figure(go.Scatter(
        x=[m["roc_auc"] for m in ms], y=[m["label"] for m in ms], mode="markers",
        marker=dict(size=11, color=[ACCENT if m["model"] == "lightgbm" else NEUTRAL for m in ms]),
        error_x=dict(type="data", symmetric=False, array=[err(m, 1) for m in ms],
                     arrayminus=[err(m, 0) for m in ms], thickness=2, width=0, color=NEUTRAL),
        hovertemplate="%{y}<br>AUC %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0.5, line_dash="dot", line_color=NEUTRAL,
                  annotation_text="0,5 = sorte", annotation_position="top")
    fig.update_layout(height=260, margin=dict(l=8, r=8, t=30, b=8), xaxis=dict(title="AUC (com IC95)"),
                      yaxis=dict(autorange="reversed"), showlegend=False)
    return fig


def _model(h: dict, key: str) -> dict:
    return next((m for m in h.get("models", []) if m.get("model") == key), {})


def _plain_backtest(hk: str, h: dict) -> str:
    """Plain-language summary of one horizon, numbers from backtest.json."""
    lg = _model(h, "lightgbm")
    vs = (h.get("vs_best") or {}).get("log_loss") or {}
    ref = _ref_name(vs.get("baseline_label"))
    verdict = {"melhor": f"foi **melhor** que {ref}, e a diferença passou no teste estatístico",
               "pior": f"foi **pior** que {ref}, e a diferença passou no teste estatístico",
               "empate": f"**empatou** com {ref}: a diferença cabe no acaso"}.get(vs.get("verdict"),
                                                                                "não tem veredito")
    prazo = "Para amanhã" if str(hk) == "1" else "Para 5 dias úteis"
    acc, share = lg.get("accuracy"), h.get("share_up_test")
    acc_txt = ""
    if not _missing(acc):
        acc_txt = f" Ele acertou a direção em {pct(acc)} dos {h.get('n_test') or '—'} dias testados"
        if not _missing(share):  # always guessing the direction that was more frequent in the test period
            word, hit = ("sobe", share) if share >= 0.5 else ("cai", 1 - share)
            acc_txt += f"; chutar sempre “{word}” acertaria {pct(hit)}"
        acc_txt += "."
    return f"**{prazo}**, o modelo {verdict}.{acc_txt}"


def section_backtest(bt: dict | None) -> None:
    st.subheader("O modelo funciona?", help=HELP["Backtest"])
    if not bt or not bt.get("available") or not bt.get("horizons"):
        st.info("Métricas do backtest indisponíveis.")
        return
    keys = sorted(bt["horizons"], key=int)
    first = bt["horizons"][keys[0]]
    any_better = any(((bt["horizons"][k].get("vs_best") or {}).get("log_loss") or {}).get("verdict") == "melhor"
                     for k in keys)
    st.markdown(f"Testamos o modelo no passado, dia a dia, de {br_date(first.get('test_first'))} a "
                f"{br_date(first.get('test_last'))}, sempre usando só o que se sabia até a véspera. Depois "
                "comparamos com o palpite mais simples possível: **chutar sempre “cara ou coroa”** (50% de chance "
                "para cada lado).")
    for hk in keys:
        st.markdown("- " + _plain_backtest(hk, bt["horizons"][hk]))
    if not any_better:
        st.markdown("**Resumo: não dá para prever a direção do dólar com estes dados**, e o painel mostra isso em "
                    "vez de esconder. É o resultado esperado: no curto prazo o câmbio se comporta quase como uma "
                    "moeda jogada para o alto. O valor do projeto está em fazer o teste do jeito certo.")
    with st.expander("Números completos (para quem quer o detalhe técnico)", icon=":material/table_chart:"):
        if not any_better:
            st.markdown("**Não. O LightGBM não bate o random walk** (o palpite fixo de 50%) em nenhum dos dois "
                        "horizontes.")
        st.caption(f"Backtest walk-forward de {br_date(first.get('test_first'))} a "
                   f"{br_date(first.get('test_last'))}, {first.get('n_folds')} re-treinos "
                   f"({bt.get('refit_freq')}), sem olhar o futuro; IC95 por bootstrap em blocos de "
                   f"{bt.get('block_len')} dias ({bt.get('n_boot')} réplicas). Rodada de "
                   f"{br_date(bt.get('run_date'))}, {bt.get('n_features')} features.")
        for tab, hk in zip(st.tabs([_h_label(k) for k in keys]), keys):
            h = bt["horizons"][hk]
            with tab:
                st.markdown(f"**{plain(h.get('summary_pt'))}**")
                rows = [{"modelo": m.get("label"), "acurácia": num(m.get("accuracy")),
                         "ROC AUC": num(m.get("roc_auc")), "AUC IC95": ci(m.get("roc_auc_ci95")),
                         "log loss": num(m.get("log_loss"), 4), "log loss IC95": ci(m.get("log_loss_ci95"), 4),
                         "Brier": num(m.get("brier"), 4), "Sharpe @3bps": num(m.get("sharpe_3bps"), 2),
                         "Sharpe IC95": ci(m.get("sharpe_3bps_ci95"), 2)}
                        for m in h.get("models", [])]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                fig = _auc_chart(h.get("models", []))
                if fig is not None:
                    st.plotly_chart(fig, width="stretch")
                st.markdown("**LightGBM contra o melhor baseline**")
                vs = [{"janela": win, "perda": LOSS_PT.get(k, k), "contra": v.get("baseline_label"),
                       "diferença": num(v.get("diff"), 5, sign=True), "IC95": ci(v.get("diff_ci95"), 5),
                       "p (DM)": num(v.get("p_dm"), 3), "veredito": VERDICT_PT.get(v.get("verdict"), "—")}
                      for win, key in (("expansiva", "vs_best"), ("rolante 5 anos", "rolling_vs_best"))
                      for k, v in (h.get(key) or {}).items()]
                if vs:
                    st.dataframe(pd.DataFrame(vs), hide_index=True, width="stretch",
                                 column_config={"veredito": st.column_config.TextColumn(width="medium")})
                bh = h.get("buy_and_hold") or {}
                st.caption("Diferença = perda do baseline − perda do LightGBM (> 0 favorece o LightGBM). DM = teste "
                           f"de Diebold-Mariano, unilateral. Referência: comprar e segurar dólar rendeu "
                           f"{pct(bh.get('ann_return'))} a.a. (Sharpe {num(bh.get('sharpe'), 2)}), sem carry. "
                           f"Sanidade com alvo embaralhado: AUC do LightGBM "
                           f"{num((h.get('sanity_shuffled_auc') or {}).get('lightgbm'))}.")
        st.markdown("- **ROC AUC**: " + HELP["AUC"] + "\n- **log loss / Brier**: " + HELP["Log loss"]
                    + " O Brier de 50% é 0,25.\n- **Sharpe @3bps**: " + HELP["Sharpe"]
                    + " Custo de 3 pontos-base por operação; ignora o carry (diferencial de juros).\n"
                    "- **IC95**: " + HELP["IC95"] + "\n- **DM**: " + HELP["Teste DM"])


# ---------------------------------------------------------------- news

def _published(row: pd.Series) -> str:
    ts = row.get("published_at_utc")
    if _missing(ts):
        return "—"
    ts = pd.Timestamp(ts)
    if row.get("published_precision") == "date":  # Google News date-only items: the hour is not real
        return ts.strftime("%d/%m/%Y")
    return ts.strftime("%d/%m/%Y %H:%M")


def section_news(news: pd.DataFrame, bt: dict | None) -> None:
    st.subheader("Notícias classificadas pelo LLM", help=HELP["LLM"])
    st.markdown("Uma IA lê as manchetes do dia e marca, para cada uma, o **tema** e se ela tende a **fortalecer** "
                "ou **enfraquecer** o real. As mais confiáveis entram na explicação da previsão.")
    ev = (bt or {}).get("classifier_eval")
    if ev:
        f = ev.get("fields", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Acerta o tema", pct(f.get("topic", {}).get("accuracy")), help=HELP["Golden set"])
        c2.metric("Acerta a direção", pct(f.get("direction_brl_relevant", {}).get("accuracy")),
                  help="Só nas manchetes relevantes do gabarito: se a notícia fortalece ou enfraquece o real.")
        c3.metric("Acerta a relevância", pct(f.get("relevance_bin", {}).get("accuracy")),
                  help="Relevância em 3 faixas: baixa, média, alta.")
        c4.metric("Números fiéis à manchete", pct(ev.get("numbers_grounded_rate")),
                  help="Parte das respostas em que todo número citado pela IA estava na manchete.")
        cal = {r.get("bin"): r for r in ev.get("calibration", [])}
        hi_txt = " e ".join(f"{pct(r['direction_accuracy'])} (faixa {r['bin']}, n={r['n']})"
                            for b, r in cal.items() if b and (b.startswith("[0.70") or b.startswith("[0.85"))
                            and not _missing(r.get("direction_accuracy")))
        lo = cal.get("[0.50, 0.70)", {})
        st.caption(f"Medido num gabarito (golden set) de {ev.get('n_items')} manchetes classificadas à mão "
                   f"({ev.get('model')}, prompt {ev.get('prompt_version')}). Com confiança ≥ 0,7 a direção acertou "
                   f"{hi_txt or '—'}; abaixo disso, {pct(lo.get('direction_accuracy'))} (n={lo.get('n')}). Por isso "
                   "só entram nas explicações notícias com confiança e relevância ≥ 0,7.")
    if news.empty:
        st.info("Nenhuma notícia rotulada ainda.")
        return
    only = st.toggle("Só as usáveis (confiança e relevância ≥ 0,7)", value=False)
    view = news[news["eligible"]] if only else news
    url = _col(view, "url", None)
    view = pd.DataFrame({
        "publicada (UTC)": view.apply(_published, axis=1) if len(view) else [],
        "manchete": view["title"], "fonte": view["publisher"],
        "tema": view["topic"].map(TOPIC_PT).fillna(view["topic"]),
        "direção": view["direction_brl"].map(DIR_PT).fillna(view["direction_brl"]),
        "confiança": view["confidence"], "relevância": view["relevance"],
        "na explicação": _col(view, "used_in_explanation", False).map({True: "✔", False: ""}),
        "link": url.where(url.astype(str).str.match(r"^https?://", na=False), None),
    })
    st.dataframe(view, hide_index=True, width="stretch", height=360,
                 column_config={
                     "manchete": st.column_config.TextColumn(width="large"),
                     "confiança": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                     "relevância": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                     "link": st.column_config.LinkColumn(display_text="abrir"),
                 })
    st.caption(f"{len(news)} notícias mais recentes com rótulo; {int(news['eligible'].sum())} passam no filtro. "
               "Uma notícia só entra na previsão de D se saiu antes da PTAX de D, mais 1 dia útil de folga. "
               "Itens do Google News sem hora mostram só a data.")


# ---------------------------------------------------------------- how it works, glossary, footer

PIPELINE_DOT = """
digraph G {
  rankdir=TB; bgcolor="transparent"; nodesep=0.3; ranksep=0.3;
  node [shape=box, style="rounded,filled", fillcolor="#dce9f9", color="#2a78d6", fontname="Helvetica",
        fontsize=10, fontcolor="#13243a", margin="0.12,0.05"];
  edge [color="#8a8986", arrowsize=0.7];
  src [label="Fontes grátis\\nBCB (PTAX, Selic, IPCA, Focus)\\nFRED · Yahoo · Google News · GDELT"];
  bronze [label="bronze\\nJSON bruto imutável\\n+ DuckDB"];
  dbt [label="dbt: silver → gold\\nfeatures diárias\\n(só dados já públicos)"];
  llm1 [label="LLM classifica notícias\\n(Gemini grátis)\\neval no golden set"];
  ml [label="ML walk-forward\\nLightGBM vs baselines"];
  exp [label="Explicação ancorada\\nLLM + validação de números\\n(senão, texto automático)"];
  gha [label="GitHub Actions\\ncron diário"];
  app [label="site_data/ → painel\\n(Streamlit)"];
  src -> bronze -> dbt -> ml -> exp -> app;
  bronze -> llm1 -> exp;
  gha -> src [style=dashed];
}
"""


def section_how() -> None:
    st.subheader("Como funciona")
    st.markdown("Todo dia útil, um robô gratuito (GitHub Actions) baixa a cotação do dólar, juros, inflação, "
                "petróleo, bolsas e notícias; organiza tudo; roda o modelo; pede para a IA explicar o resultado "
                "com os números reais; e publica esta página.")
    left, right = st.columns([2, 3])
    with left:
        st.graphviz_chart(PIPELINE_DOT, width="content")
    with right:
        st.markdown(
            "**Garantias contra vazamento (olhar o futuro sem querer):**\n"
            "- Toda linha do silver tem uma `available_date`: o primeiro dia útil em que o dado já era público na "
            "hora da PTAX (13h). O gold junta as séries por essa data, **nunca pela data da observação**.\n"
            "- Séries do FRED usam a data da 1ª divulgação (vintages do ALFRED), não a data de referência.\n"
            "- Testes do dbt recalculam cada regra por outro caminho e reprovam o build se algum dado aparecer antes "
            "da hora. Um teste de mutação (juntar pela data da observação) gera milhares de violações, ou seja, os "
            "testes pegam o vazamento clássico.\n"
            "- No backtest, o treino de cada bloco para antes do primeiro dia do teste (*purge* de 1 e 5 linhas), o "
            "tuning é feito só dentro do treino e um alvo embaralhado dá AUC perto de 0,5.\n"
            "- Notícias entram com 1 dia útil de defasagem; o LLM da explicação só recebe os números do payload.\n"
            "- O GitHub Actions roda tudo uma vez por dia útil e publica os arquivos do painel na branch `data`.",
            help=HELP["Vazamento"])


def section_glossary() -> None:
    with st.expander("Glossário: o que quer dizer cada termo", icon=":material/dictionary:"):
        st.markdown("\n".join(f"- **{k}**: {v}" for k, v in HELP.items()))


def footer(d: Data) -> None:
    st.divider()
    st.markdown("**Não é recomendação de investimento.** Este é um projeto de portfólio que mostra um pipeline de "
                "dados; as probabilidades são próximas de 50% e não devem orientar compra ou venda de dólar.")
    s = (d.meta or {}).get("sources", {})
    names = {"remoto": "branch `data`", "local": "pasta local", "ausente": "ausente"}
    groups: dict[str, list[str]] = {}
    for f, o in d.origin.items():
        groups.setdefault(names.get(o, o), []).append(f"`{f}`")
    origin = "; ".join(f"{k}: {', '.join(v)}" for k, v in groups.items())
    st.caption(f"Origem dos arquivos: {origin}. Exportado em {(d.meta or {}).get('exported_at_utc') or '—'} (UTC). "
               f"PTAX até {br_date(s.get('ptax_last_date'))} · gold até {br_date(s.get('gold_last_date'))} · "
               f"notícias carregadas em {s.get('news_loaded_at_utc') or '—'} · backtest de "
               f"{br_date(s.get('backtest_run_date'))}. Projeto de portfólio, não é recomendação de investimento. "
               "Atualiza nos dias úteis, normalmente à noite (Brasília); o GitHub às vezes atrasa. "
               "Código: [github.com/gustavohfig/radar-do-real](https://github.com/gustavohfig/radar-do-real).")


def main() -> None:
    st.set_page_config(page_title="Radar do Real", page_icon=":material/radar:", layout="wide")
    d = Data()
    if d.meta and d.meta.get("schema_version") != SCHEMA_VERSION:
        st.warning(f"Versão do schema dos dados ({d.meta.get('schema_version')}) diferente da esperada "
                   f"({SCHEMA_VERSION}); algumas seções podem falhar.")
    if d.meta is None and d.latest is None:
        st.title("Radar do Real")
        st.error("Não encontrei os dados do painel (site_data/). Rode `python -m app.export` ou confira "
                 "RADAR_DATA_URL.")
        return
    hero(d.latest, d.backtest)
    section_today(d.latest, d.backtest)
    section_chart(d.ptax, d.hist)
    section_history(d.hist)
    section_backtest(d.backtest)
    section_news(d.news, d.backtest)
    section_how()
    section_glossary()
    footer(d)


main()
