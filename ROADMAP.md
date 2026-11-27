# Roteiro — Radar do Real

Este arquivo acompanha o andamento das fases do projeto e é atualizado a cada entrega.

| # | Fase | Status | Commits |
|---|------|--------|---------|
| 1 | Setup (estrutura, venv, repositório, agentes) | ✅ Concluída | b599d57 |
| 2 | Histórico do PTAX (BCB SGS 1 e 10813) na camada bronze | ✅ Concluída | 315d447, 3123243, 4a7e037 (melhorias das revisões) |
| 3 | Demais fontes na camada bronze: Selic, IPCA e CDI (BCB), expectativas Focus, FRED (DXY, juros 10 anos dos EUA, Fed Funds, VIX, Brent) e yfinance (USDBRL, Ibovespa, EWZ) | ✅ Concluída | (este commit) |
| 4 | Notícias na camada bronze (Google News RSS ou GDELT) | 🔄 Em andamento | |
| 5 | dbt: camada silver (tipos, dias úteis do Brasil, corte no Plano Real) e gold (features diárias que só usam informação disponível até o dia) | ⏳ Pendente | |
| 6 | LLM (Gemini grátis) classifica as notícias, com uma planilha de respostas corretas para medir a acurácia | ⏳ Pendente | |
| 7 | ML: baseline ingênuo contra LightGBM, testado em janelas sucessivas no tempo | ⏳ Pendente | |
| 8 | Previsão diária para 1 e 5 dias úteis, com a explicação do LLM baseada nos dados reais | ⏳ Pendente | |
| 9 | GitHub Actions rodando tudo todo dia | ⏳ Pendente | |
| 10 | Painel Streamlit e README de portfólio | ⏳ Pendente | |

## Como cada fase é entregue

O dono da fase (`de` ou `dev`) implementa. Em seguida, o `dev-teste-reviewer` revisa, testa e dá o veredito APROVADO ou REPROVADO. O commit só é feito depois da aprovação.

## Pendências conhecidas

Sugestões do revisor na Fase 3 (nenhuma bloqueante):
- `bronze_upsert.upsert_frame` deve recusar chaves duplicadas no frame (hoje o DuckDB mantém a primeira linha em silêncio; teste `xfail` já escrito).
- `run_all`: isolar a falha por série SGS (hoje uma série com erro aborta as seguintes).
- README da Fase 3: documentar como risco de vazamento a defasagem semanal do FRED (DEXBZUS, DTWEXBGS) e o fato de o bronze guardar só a última vintage.
- `bronze_upsert`: não perder a exceção original se o ROLLBACK falhar; `fetchone` → `fetchall`.
- Unificar o upsert do `bcb_sgs` com o `bronze_upsert`.
- Data dos arquivos do bronze em `America/Sao_Paulo` em todas as fontes (FRED e Yahoo usam UTC).
- Yahoo: detecção de 404 frágil e config global do yfinance alterado a cada chamada.
- Silver (Fase 5): descartar barras do Yahoo com O/H/L = 0 e com close fora de [low, high]; ler do DuckDB, não dos JSON (há páginas órfãs).
- `pytest` sem `-m` também roda os testes de rede (adicionar `addopts`).
