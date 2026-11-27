# Roteiro — Radar do Real

Este arquivo acompanha o andamento das fases do projeto e é atualizado a cada entrega.

| # | Fase | Status | Commits |
|---|------|--------|---------|
| 1 | Setup (estrutura, venv, repositório, agentes) | ✅ Concluída | b599d57 |
| 2 | Histórico do PTAX (BCB SGS 1 e 10813) na camada bronze | ✅ Concluída | 315d447, 3123243, 4a7e037 (melhorias das revisões) |
| 3 | Demais fontes na camada bronze: Selic, IPCA e CDI (BCB), expectativas Focus, FRED (DXY, juros 10 anos dos EUA, Fed Funds, VIX, Brent) e yfinance (USDBRL, Ibovespa, EWZ) | ✅ Concluída | 1812cdf |
| 4 | Notícias na camada bronze (Google News RSS e GDELT) | ✅ Concluída | a183fc8 |
| 5 | dbt: camada silver (tipos, dias úteis do Brasil, corte no Plano Real) e gold (features diárias que só usam informação disponível até o dia) | ✅ Concluída | (este commit) |
| 6 | LLM (Gemini grátis) classifica as notícias, com uma planilha de respostas corretas para medir a acurácia | ✅ Concluída (6.1 pendente) | 79ba621 |
| 7 | ML: baseline ingênuo contra LightGBM, testado em janelas sucessivas no tempo | 🔄 Em andamento | |
| 8 | Previsão diária para 1 e 5 dias úteis, com a explicação do LLM baseada nos dados reais | 🔄 Em andamento | |
| 9 | GitHub Actions rodando tudo todo dia | ⏳ Pendente | |
| 10 | Painel Streamlit e README de portfólio | ⏳ Pendente | |

## Como cada fase é entregue

O dono da fase (`de` ou `dev`) implementa. Em seguida, o `dev-teste-reviewer` revisa, testa e dá o veredito APROVADO ou REPROVADO. O commit só é feito depois da aprovação.

## Pendências conhecidas

As pendências da revisão da Fase 3 foram resolvidas no commit "Fase 3.1". As regras de limpeza para o silver (Fase 5) estão em `ingestion/README.md`, seção "Regras para o silver".

Sugestões opcionais da revisão da Fase 3.3: documentar que um KeyboardInterrupt durante o ROLLBACK mascara a exceção original; deixar explícito na docstring de `run_in_transaction` que só `TransactionException` cai para DEBUG.

Fase 6.1 (revisão da Fase 6; nenhuma afeta a rotina diária):
- Bug: `--input` com `--since` quebra com data com fuso (`enrichment/news_source.py:70`; teste xfail).
- Bug: o orçamento lê o relógio real em vez do injetado (`enrichment/classifier.py:222`; teste xfail).
- CLI sai com código 0 mesmo parando no meio; `--dry-run` cria o SQLite; rótulo do Ollama no cache é reaproveitado para sempre; resposta vazia é tentada 5 vezes; marcar "cota esgotada hoje" após 429 diário; `numbers_grounded` com "5.000" vs "5000"; `id` numérico no JSONL.
- Prompt v2: "dólar subiu = real enfraqueceu", campo `is_market_recap`, critério de neutro, 6–8 exemplos fixos fora do golden set.
- Filtros na ingestão de notícias (homônimos de Powell, CDS-PP, obituários).
- `requirements-dev.txt`: remover `colorama` e `packaging`, que agora estão no `requirements.txt`.

Fase 4.1 (revisão da Fase 4; nenhuma bloqueante):
- Reservar parte do prazo do GDELT para os artigos (hoje as timelines podem gastar os 20 min).
- `ingestion/README.md:301` ainda diz que `QueryFailures` dá exit 1 (throttling dá 0).
- Retry do GDELT detecta transitório pelo texto da mensagem; trocar por exceção tipada.
- Trecho de janela truncada no incremental nunca é relido.
- Resumo do CLI do Google se perde quando uma query falha.
- `run_all.GDELT_MAX_MINUTES` global alterado pelo `main()`.
- Backfill de artigos do GDELT 2024–2026 pendente (várias execuções por causa do 429).

Fase 5 (limitações conhecidas, ver `dbt/README.md`):
- VIX, Brent e 10 anos vêm do Yahoo (D-1); Brent `BZ=F` só desde 2007-07-30 (`is_complete` 2007 = 41,4%) e sem ajuste de rolagem.
- DFF/DGS2/DTWEXBGS: `greatest(regra de calendário, 1ª vintage ALFRED estrita)`; antes do ALFRED, só a regra.
- Auditoria `fred_first_seen` só vale para observações a partir de 2026-11-28.
- Sugestão: `fred_first_seen.read_file` descarta o fuso sem converter para UTC.

