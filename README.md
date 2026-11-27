# Radar do Real

> **Em construção**

Pipeline de engenharia de dados que coleta o histórico do dólar (PTAX/BCB), dados macro do Brasil e do mundo (FRED, Focus) e notícias, usa um LLM (Gemini free tier) para classificar notícias e explicar a previsão, e prevê a tendência USD/BRL para os próximos dias.

**Stack:** Python, DuckDB, dbt, GitHub Actions, Streamlit.

**Nota honesta:** prever a direção do câmbio é difícil e o mercado é, em grande parte, imprevisível no curto prazo. Por isso, o modelo é sempre comparado com um baseline ingênuo (ex.: "amanhã igual a hoje"); se não superar o baseline, isso será reportado.

## Desenvolvimento

Requer Python 3.12.

```bash
py -3.12 -m venv .venv                                            # Windows (no Linux/macOS: python3.12 -m venv .venv)
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt   # Windows (no Linux/macOS: .venv/bin/python)
```

`requirements-dev.txt` inclui as dependências de produção (`requirements.txt`) e as de teste (pytest).

Ingestão completa (BCB SGS, Focus, FRED e Yahoo Finance → `data/bronze/` e DuckDB); precisa de `FRED_API_KEY` no `.env`:

```bash
.venv/Scripts/python.exe -m ingestion.run_all
```

Testes:

```bash
.venv/Scripts/python.exe -m pytest tests -m "not network"   # testes de unidade, sem rede
.venv/Scripts/python.exe -m pytest tests -m network         # integração: chama a API real do BCB
```

No Linux/macOS, troque `.venv/Scripts/python.exe` por `.venv/bin/python`.
