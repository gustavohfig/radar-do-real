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
.venv/Scripts/python.exe -m pytest              # só testes de unidade, sem rede (padrão do pytest.ini)
.venv/Scripts/python.exe -m pytest -m network    # integração: chama as APIs reais (BCB, Focus, FRED, Yahoo)
```

O `pytest.ini` define `testpaths = tests` e `addopts = -m "not network"`. Um `-m` na linha de comando
sobrescreve o padrão (vale o último `-m`). Evite rodar os testes de rede em sequência: o BCB tem WAF que
bloqueia rajadas de requisições.

No Linux/macOS, troque `.venv/Scripts/python.exe` por `.venv/bin/python`.
