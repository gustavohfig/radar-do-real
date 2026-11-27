# Roteiro — Radar do Real

Este arquivo acompanha o andamento das fases do projeto e é atualizado a cada entrega.

| # | Fase | Status | Commits |
|---|------|--------|---------|
| 1 | Setup (estrutura, venv, repositório, agentes) | ✅ Concluída | b599d57 |
| 2 | Histórico do PTAX (BCB SGS 1 e 10813) na camada bronze | ✅ Concluída | 315d447, 3123243, 4a7e037 (melhorias das revisões) |
| 3 | Demais fontes na camada bronze: Selic, IPCA e CDI (BCB), expectativas Focus, FRED (DXY, juros 10 anos dos EUA, Fed Funds, VIX, Brent) e yfinance (USDBRL, Ibovespa, EWZ) | 🔄 Em andamento | |
| 4 | Notícias na camada bronze (Google News RSS ou GDELT) | ⏳ Pendente | |
| 5 | dbt: camada silver (tipos, dias úteis do Brasil, corte no Plano Real) e gold (features diárias que só usam informação disponível até o dia) | ⏳ Pendente | |
| 6 | LLM (Gemini grátis) classifica as notícias, com uma planilha de respostas corretas para medir a acurácia | ⏳ Pendente | |
| 7 | ML: baseline ingênuo contra LightGBM, testado em janelas sucessivas no tempo | ⏳ Pendente | |
| 8 | Previsão diária para 1 e 5 dias úteis, com a explicação do LLM baseada nos dados reais | ⏳ Pendente | |
| 9 | GitHub Actions rodando tudo todo dia | ⏳ Pendente | |
| 10 | Painel Streamlit e README de portfólio | ⏳ Pendente | |

## Como cada fase é entregue

O dono da fase (`de` ou `dev`) implementa. Em seguida, o `dev-teste-reviewer` revisa, testa e dá o veredito APROVADO ou REPROVADO. O commit só é feito depois da aprovação.

## Pendências conhecidas

- 4 sugestões do revisor em `ingestion/common.py` (remover `_json_body_problem` sem uso, documentar que o JSON em cache é compartilhado e o efeito de `dataclasses.replace`, e passar `parsed=` por nome) — entram na revisão da Fase 3.
- `yfinance` precisa entrar no `requirements.txt` (Fase 3).
