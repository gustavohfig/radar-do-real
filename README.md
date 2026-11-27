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

Camadas silver e gold com dbt (detalhes em `dbt/README.md`):

```bash
.venv/Scripts/python.exe -m dbt.cli.main build --profiles-dir dbt --project-dir dbt --target prod
```

## Classificação das notícias com LLM (`enrichment/`)

Lê as notícias do bronze (`bronze.news`) que ainda não têm rótulo, manda os títulos (e descrições) em lotes para o
Gemini e grava um rótulo por notícia em `enrichment.news_labels` (chave `news_id` + `prompt_version`):
`relevance` (0–1), `direction_brl` (fortalece_real / enfraquece_real / neutro), `confidence` (0–1), `topic`
(politica_monetaria_br, fiscal_br, politica_br, fed_eua, macro_global, commodities, fluxo_cambial, outro), `horizon`
(curto / medio / longo) e `rationale` (até 200 caracteres). O prompt fica versionado em `enrichment/prompts/`.

- **Grátis:** modelo `gemini-3.5-flash-lite` (estável, entrada e saída gratuitas no free tier; consulta de 27/11/2026).
  O Google não publica mais os limites por modelo do free tier na documentação (só na página logada do AI Studio),
  por isso os padrões são conservadores: 10 requisições/minuto (`GEMINI_RPM`) e 200 requisições/dia
  (`GEMINI_DAILY_BUDGET`, contadas no dia do Pacífico, quando a cota do Google reinicia). Com 25 notícias por
  requisição, isso dá até 5.000 notícias/dia, com cerca de 170 tokens por notícia.
- **Sem retrabalho:** cache em `data/llm_cache/llm_cache.sqlite` por hash de (texto normalizado + modelo + versão do prompt).
  A mesma notícia nunca é enviada duas vezes; o mesmo arquivo guarda o log de chamadas e tokens.
- **Robustez:** valida a resposta com Pydantic, reenvia só os ids que faltaram ou vieram inválidos, faz retry com backoff
  em 429/5xx e cai para o Ollama local (`OLLAMA_URL`, `OLLAMA_MODEL`) quando a cota acaba ou o Gemini falha.
  Sem Ollama rodando, o comando para limpo e mantém o que já foi rotulado.
- Precisa de `GEMINI_API_KEY` no `.env` (chave grátis do Google AI Studio). Os dados do free tier podem ser usados
  pelo Google para melhorar os produtos; aqui só vão manchetes públicas.

```bash
.venv/Scripts/python.exe -m enrichment.classify_news --limit 50 --dry-run   # mostra o que faria (sem chamar o LLM)
.venv/Scripts/python.exe -m enrichment.classify_news --limit 500            # classifica até 500 notícias novas
.venv/Scripts/python.exe -m enrichment.classify_news --since 2026-11-01     # só notícias a partir da data
.venv/Scripts/python.exe -m enrichment.classify_news --input amostra.jsonl  # lê de um JSONL (id, title, description)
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
