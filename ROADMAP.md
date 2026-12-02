# Roteiro — Radar do Real

Este arquivo acompanha o andamento das fases do projeto e é atualizado a cada entrega.

| # | Fase | Status | Commits |
|---|------|--------|---------|
| 1 | Setup (estrutura, venv, repositório, agentes) | ✅ Concluída | b599d57 |
| 2 | Histórico do PTAX (BCB SGS 1 e 10813) na camada bronze | ✅ Concluída | 315d447, 3123243, 4a7e037 (melhorias das revisões) |
| 3 | Demais fontes na camada bronze: Selic, IPCA e CDI (BCB), expectativas Focus, FRED (DXY, juros 10 anos dos EUA, Fed Funds, VIX, Brent) e yfinance (USDBRL, Ibovespa, EWZ) | ✅ Concluída | 1812cdf |
| 4 | Notícias na camada bronze (Google News RSS e GDELT) | ✅ Concluída | a183fc8 |
| 5 | dbt: camada silver (tipos, dias úteis do Brasil, corte no Plano Real) e gold (features diárias que só usam informação disponível até o dia) | ✅ Concluída | f7b08de |
| 6 | LLM (Gemini grátis) classifica as notícias, com uma planilha de respostas corretas para medir a acurácia | ✅ Concluída | 79ba621, cb5d9e4 (6.1) |
| 7 | ML: baseline ingênuo contra LightGBM, testado em janelas sucessivas no tempo | ✅ Concluída | fe45e8a |
| 8 | Previsão diária para 1 e 5 dias úteis, com a explicação do LLM baseada nos dados reais | ✅ Concluída | fe45e8a |
| 9 | GitHub Actions rodando tudo todo dia | ✅ Concluída, 1ª publicação em 28/11 | f264d05 |
| 10 | Painel Streamlit e README de portfólio | ✅ Concluída, no ar em https://radar-do-real.streamlit.app | f264d05 |

## Como cada fase é entregue

O dono da fase (`de` ou `dev`) implementa. Em seguida, o `dev-teste-reviewer` revisa, testa e dá o veredito APROVADO ou REPROVADO. O commit só é feito depois da aprovação.

## Pendências conhecidas

As pendências da revisão da Fase 3 foram resolvidas no commit "Fase 3.1". As regras de limpeza para o silver (Fase 5) estão em `ingestion/README.md`, seção "Regras para o silver".

Sugestões opcionais da revisão da Fase 3.3: resolvidas (5ef6e65).

Fase 6.1 (revisão da Fase 6; nenhuma afeta a rotina diária):
- Bug: `--input` com `--since` quebra com data com fuso (`enrichment/news_source.py:70`; teste xfail).
- Bug: o orçamento lê o relógio real em vez do injetado (`enrichment/classifier.py:222`; teste xfail).
- CLI sai com código 0 mesmo parando no meio; `--dry-run` cria o SQLite; rótulo do Ollama no cache é reaproveitado para sempre; resposta vazia é tentada 5 vezes; marcar "cota esgotada hoje" após 429 diário; `numbers_grounded` com "5.000" vs "5000"; `id` numérico no JSONL.
- Prompt v2: "dólar subiu = real enfraqueceu", campo `is_market_recap`, critério de neutro, 6–8 exemplos fixos fora do golden set.
- Filtros na ingestão de notícias (homônimos de Powell, CDS-PP, obituários).
- `requirements-dev.txt`: remover `colorama` e `packaging`, que agora estão no `requirements.txt`.

Fase 4.1: resolvida (5ef6e65). Sobra: backfill de artigos do GDELT só cobre set–nov/2026 (628 notícias) por causa do 429; chegar a 2024 exige ~20 execuções. **Em andamento no GitHub Actions**: `.github/workflows/backfill_gdelt.yml` (16:41 e 19:41 UTC, 50 min cada, mesmo grupo de concorrência do `daily`, publica só o `radar_state.tar.gz`; um portão (`scripts/backfill_gate.py`, que reaproveita o `daily_gate`) pula a execução quando o painel ainda deve uma previsão, para não disputar a fila com as reservas do `daily`). Ele vira no-op quando `news_gdelt --check-backfill --backfill-since 2024-01-01` diz `backfill_done=true`; aí remover o workflow (`docs/automation.md`). Os artigos antigos ficam sem rótulo do LLM até um `classify_news --since 2024-01-01`.

Fase 5 (limitações conhecidas, ver `dbt/README.md`):
- VIX, Brent e 10 anos vêm do Yahoo (D-1); Brent `BZ=F` só desde 2007-07-30 (`is_complete` 2007 = 41,4%) e sem ajuste de rolagem.
- DFF/DGS2/DTWEXBGS: `greatest(regra de calendário, 1ª vintage ALFRED estrita)`; antes do ALFRED, só a regra.
- Auditoria `fred_first_seen` só vale para observações a partir de 2026-11-28.
- Download tardio do FRED vira piso (`first_seen_available_date`) e só gera WARN, sem reprovar o build (5ef6e65).
- Sugestões: alerta no CI quando o atraso passar de ~2 dias úteis (com `max_age_daily_fred = 14`, DFF/DGS2 ficam nulos e `is_complete` cai); tratar `first_seen` nulo dentro do escopo como "visto hoje" caso o passo falhe e o dbt rode mesmo assim.

Fase 7 (resultado oficial, 35 features, sem `fx_spread_bps` e com `focus_fx_month_gap`): LightGBM não bate o random walk. h=1 AUC 0,518 [0,500; 0,535], Δlog loss −0,00135 [−0,00407; +0,00139], DM p 0,837 (empate); h=5 significativamente pior (Δ −0,00934 [−0,01641; −0,00278]); janela rolante significativamente pior nos dois horizontes. Detalhes em `ml/README.md` e `ml/results/`.

Fase 8.1 (revisão; nenhuma bloqueante):
- `explain.py:446` `_clauses` separa no ":" e recusa manchetes como "Dólar em queda: 52,5% de chance".
- Recusa seguida de falha de provedor conta como recusa e nunca é refeita (`explain.py:774`).
- Datas por extenso ("26 de novembro") são recusadas; acompanhar `attempts_json`.
- `fx_spread_bps` é o maior fator no h=5 (artefato de microestrutura): tirar do modelo ou dos fatores explicáveis.
- `_SNAKE_RE` só pega minúsculas.
- `--provider template` é idempotente; ajustar a descrição no `ml/README_daily.md`.
- Teste `test_dbt_project.py::test_yahoo_partial_bars_dropped_by_build_clock` depende da hora/dia em que roda (falhou num sábado ~21h BRT) — dono: `de`.
- Parágrafos de README raiz das Fases 7 e 8 ficam para a Fase 10.

Pendências 6.1 e 8.1: resolvidas (cb5d9e4). Sobras (não bloqueantes):
- `classify_v2` avaliado no golden set em 28/11 (`enrichment/README.md`, seção "Avaliação classify_v1 vs classify_v2"). A direção nos relevantes melhorou (F1 macro 67,1% → 80,3%, IC 95% do Δ [+1,7; +25,4] p.p., McNemar p = 0,22) e houve 0 inversões de sinal (eram 2). Mas a relevância `alta` (F1 81,1% → 72,4%, 34 itens) e o tema `commodities` (100% → 75%) pioraram, e a calibração mudou. **O padrão continua `classify_v1`.** Antes de um `classify_v3`: `explain.py` e `ml/news.py` estão fixos em `classify_v1` (não leem o `Settings`), os cortes de confiança 0,7 precisam ser recalibrados, e é preciso planejar o backfill dos rótulos.
- Filtro de ruído: falsos positivos documentados ("Powell sinaliza…", "CDS de 5 anos do Brasil", "Bank CDs").
- `fallback_names` não consulta `quota_exhausted_today`; template regravado com 0 chamadas em dia de cota estourada; `ROLLBACK` no `except` de `store.save_labels` pode mascarar o erro.
- `fx_spread_bps` fora do modelo (artefato de microestrutura); veredito do backtest igual.

Fases 9 e 10 (sobras das revisões; nenhuma bloqueante):
- Efeito do `keepalive.yml` (evitar que o GitHub desligue o cron após 60 dias sem commit) não dá para verificar antes de acontecer.
- `git fetch ... 2>/dev/null` no job `publish` esconde erro de rede (inofensivo: cai no caminho "branch inexistente").
- Placar ao vivo começa vazio (as 4 previsões locais são retroativas: gravadas depois das 13h BRT do dia útil seguinte). Com 0 resolvidas, trocar o aviso de amostra pequena por um `st.info` "ainda não há previsões ao vivo".
- Legenda do gráfico (`app/streamlit_app.py:317`): "depois da PTAX seguinte à data dos dados" vale para os dois horizontes; card "A previsão de hoje" sem selo de retroativa/alvo já passou.
- Vigiar no CI se as rodadas saem com `as_of` = D−1 (PTAX de D ainda fora do SGS às 19:17); se sim, o placar nunca sai de 0 — mostrar `history_live_resolved` no resumo do workflow nas primeiras semanas.
- Passos do dono: feitos em 28/11 (secrets, bootstrap, 1ª execução com publicação e deploy no Streamlit Cloud). O Python do app ficou no padrão do Streamlit Cloud, não no 3.12.
