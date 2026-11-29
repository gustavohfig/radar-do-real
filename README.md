# Radar do Real

**Para onde vai o dólar amanhã e daqui a uma semana?** O Radar do Real é um pipeline de dados que roda sozinho todo
dia útil. Ele coleta o câmbio, dados macro do Brasil e do mundo e notícias, usa um LLM para classificar as notícias e
para explicar a previsão em português, e publica num painel a probabilidade de alta ou queda do USD/BRL em 1 e 5
dias úteis, com o placar de acertos.

**Painel ao vivo:** [radar-do-real.streamlit.app](https://radar-do-real.streamlit.app) ·
**Custo:** R$ 0 · **Stack:** Python 3.12, DuckDB, dbt, LightGBM, Gemini (free tier), GitHub Actions e Streamlit

> **Resultado honesto:** o modelo **não bate o random walk** (o palpite fixo de 50%). Em 1 dia há empate
> estatístico; em 5 dias, ele é significativamente pior. O projeto mostra isso no painel. A parte forte daqui é a
> engenharia: dados sem vazamento, avaliação rigorosa e IA com verificação. O valor não está num sinal mágico.

## O problema

Prever a direção do câmbio no curto prazo é notoriamente difícil. Um modelo que acerta 52% pode parecer bom e ser
só sorte, ou pior: pode estar "olhando o futuro" sem querer, porque um dado entra no dia em que foi medido e não
no dia em que ficou público. O projeto responde três perguntas com rigor de produção:

1. Dá para montar, de graça, um pipeline diário confiável com fontes públicas (BCB, FRED, Yahoo, notícias)?
2. Com dados **sem vazamento**, algum modelo bate as referências simples?
3. Dá para usar um LLM no pipeline sem que ele invente números?

## Arquitetura

```mermaid
flowchart LR
    subgraph Fontes["Fontes grátis"]
        BCB["BCB: PTAX, Selic, CDI, IPCA, Focus"]
        FRED["FRED / ALFRED: juros EUA, dólar global"]
        YF["Yahoo: VIX, Brent, Ibovespa, EWZ, DXY"]
        NEWS["Google News RSS + GDELT"]
    end
    Fontes --> BRONZE["bronze<br/>JSON bruto imutável + DuckDB"]
    BRONZE --> SILVER["dbt silver<br/>tipos, dias úteis BR, available_date"]
    SILVER --> GOLD["dbt gold<br/>features diárias as-of D"]
    BRONZE --> CLS["LLM classifica notícias<br/>(Gemini, saída validada)"]
    CLS --> EVAL["eval no golden set<br/>77 manchetes rotuladas"]
    GOLD --> ML["ML walk-forward<br/>LightGBM vs baselines"]
    ML --> PRED["previsão diária h=1 e h=5<br/>+ SHAP"]
    CLS --> EXP["explicação ancorada<br/>LLM + validação de números"]
    PRED --> EXP
    EXP --> SITE["app.export → site_data/<br/>(branch data)"]
    SITE --> APP["Painel Streamlit"]
    GHA["GitHub Actions<br/>cron diário"] -.-> Fontes
```

| camada | o que faz | onde |
|---|---|---|
| Ingestão | BCB SGS (PTAX, Selic, CDI, IPCA), expectativas Focus, FRED com as datas de 1ª divulgação (ALFRED), Yahoo Finance e notícias. Idempotente (dedupe por chave natural), incremental, HTTP com timeout e retry | `ingestion/` |
| bronze | JSON bruto imutável em `data/bronze/` e tabelas no DuckDB | `data/` |
| silver / gold | dbt sobre DuckDB: tipos, calendário de dias úteis BR, corte no Plano Real, `available_date` por série e as features diárias que só usam o que já era público na PTAX de D | `dbt/` |
| LLM | classificação das notícias (tema, direção, confiança) e explicação da previsão; cache por hash, orçamento do free tier, fallback Ollama e depois template | `enrichment/` |
| ML | backtest walk-forward, baselines, IC por bootstrap em blocos, Diebold-Mariano, previsão diária com SHAP | `ml/` |
| Orquestração | GitHub Actions diário: ingestão → dbt → LLM → ML → export | `.github/workflows/` |
| Painel | Streamlit lendo arquivos pequenos publicados na branch `data` | `app/` |

## Como a IA entra no pipeline

**1. Classificação de notícias com avaliação.** O Gemini (`gemini-3.5-flash-lite`, free tier) lê as manchetes em
lotes e devolve, para cada uma, a relevância, a direção para o real (fortalece / enfraquece / neutro), a confiança,
o tema e o horizonte. A saída passa por Pydantic, os ids que vierem inválidos são reenviados, e o cache por hash
garante que nenhuma manchete seja paga (em cota) duas vezes. A qualidade é medida num **golden set de 77 manchetes
rotuladas à mão** (`eval/results/llm_eval_classify_v1.md`):

| campo | n | acurácia |
|---|---|---|
| tema | 77 | 93,5% |
| direção (só notícias relevantes) | 56 | 76,8% |
| relevância (3 faixas) | 77 | 76,6% |

A confiança do LLM é informativa. Na faixa de 0,5 a 0,7, a direção acertou 40% (n=15); de 0,7 a 0,85, 88,6%
(n=35); acima de 0,85, 100% (n=6). Por isso só entram na explicação as notícias com confiança e relevância ≥ 0,7.

**2. Explicação ancorada, com validação dos números.** O LLM recebe um payload fechado: datas, PTAX, probabilidades,
os 4 fatores com maior |SHAP| (já formatados em PT-BR) e as notícias disponíveis até a data. A resposta é
rejeitada se:

- trouxer **um número ou uma data que não esteja no payload** (aceita vírgula ou ponto e arredondamento para menos
  casas, mas nunca para inteiro; o sinal precisa bater);
- citar fatores ou notícias que não estão no payload, ou mudar o valor ou o efeito de um fator;
- puser a probabilidade de alta junto de uma palavra de queda, ou o contrário.

Se a resposta for reprovada, há uma nova tentativa com a lista de erros. Se falhar de novo, ou se a cota acabar,
sai um **texto automático** montado só com os dados. O painel marca cada explicação como "verificada" ou "texto
automático".

## Garantias contra vazamento

- **`available_date` em toda linha do silver**: é o primeiro dia útil BR em que o dado já era público às 13h (a
  hora da PTAX). O gold junta as séries pela disponibilidade, **nunca pela data da observação**.
- **Datas reais de divulgação**: as séries diárias do FRED (DFF, DGS2, DTWEXBGS) usam a 1ª vintage do ALFRED. Desde
  2012, **0** dias do gold usam um valor antes dessa vintage.
- **Testes que recalculam a regra por outro caminho** (`dbt/tests/`). Um teste de mutação, que junta pela data da
  observação, gera 5.202 violações no DTWEXBGS e 8.104 no IPCA. Ou seja, os testes pegam o vazamento clássico.
- **Backtest com purge**: o treino de cada bloco só usa linhas cujo alvo saiu antes do 1º dia do teste. O tuning
  acontece só dentro do treino. A checagem com alvo embaralhado dá AUC perto de 0,5.
- **Notícias com defasagem**: uma notícia só conta para D se saiu antes da PTAX de D, mais 1 dia útil de folga (as
  manchetes de fechamento descrevem o próprio dia).

Os detalhes estão em `dbt/README.md` ("Regras de disponibilidade") e em `ml/README.md`.

## Resultado do modelo

Backtest walk-forward de 02/01/2012 a 25/11/2026 (3.731 dias em 1d e 3.727 em 5d). São 60 re-treinos trimestrais em
janela expansiva, com 35 features do gold, e IC95 por bootstrap em blocos de 20 dias. É a rodada oficial de
27/11/2026: sem `fx_spread_bps` (artefato de microestrutura) e com `focus_fx_month_gap` (distância entre o dólar do
Focus para o fim do mês e a PTAX). O relatório completo está em `ml/results/backtest_2026-11-27.md`, e as
sensibilidades estão em `ml/README.md`.

| h | modelo | acurácia | ROC AUC [IC95] | log loss [IC95] | Sharpe @3bps [IC95] |
|---|---|---|---|---|---|
| 1 | random walk (P = 0,5) | 0,481 | 0,500 | 0,6931 | 0 (fica fora) |
| 1 | momentum 1d | 0,514 | 0,498 | 0,6941 | 0,33 [−0,09; 0,79] |
| 1 | logística | 0,504 | 0,504 | 0,6945 | −0,10 [−0,61; 0,45] |
| 1 | **LightGBM** | 0,513 | 0,518 [0,500; 0,535] | 0,6945 [0,6917; 0,6972] | 0,30 [−0,21; 0,79] |
| 5 | random walk (P = 0,5) | 0,498 | 0,500 | 0,6931 | 0 (fica fora) |
| 5 | logística | 0,519 | 0,492 | 0,7010 | 0,18 [−0,33; 0,71] |
| 5 | **LightGBM** | 0,490 | 0,470 [0,438; 0,502] | 0,7025 [0,6958; 0,7093] | −0,15 [−0,69; 0,39] |

A tabela seguinte compara o LightGBM com o melhor baseline (o random walk), em log loss. A diferença é a perda do
baseline menos a do LightGBM; um valor positivo favorece o LightGBM.

| h | janela | diferença [IC95] | DM (HLN) | p | veredito |
|---|---|---|---|---|---|
| 1 | expansiva | −0,00135 [−0,00407; +0,00139] | −0,98 | 0,837 | empate estatístico |
| 1 | rolante de 5 anos | −0,00278 [−0,00521; −0,00040] | −2,35 | 0,991 | significativamente pior |
| 5 | expansiva | −0,00934 [−0,01641; −0,00278] | −2,88 | 0,998 | significativamente pior |
| 5 | rolante de 5 anos | −0,00921 [−0,01621; −0,00228] | −2,73 | 0,997 | significativamente pior |

**Leitura:**

- **1 dia.** A AUC é de 0,518, com IC95 [0,500; 0,535], que já encosta em 0,5. Há no máximo um sinal de ordenamento
  muito fraco. Ele não vira probabilidade melhor que 50% (log loss de 0,6945 contra 0,6931) nem estratégia significativa
  (o IC do Sharpe contém 0).
- **5 dias.** O modelo aprende relações de juros e inflação que mudam de regime e perde para o cara ou coroa.
- **Janela rolante de 5 anos.** O modelo fica significativamente pior nos dois horizontes.
- **Sensibilidades.** Tirar o Brent, o VIX ou as séries diárias do FRED não muda o veredito.
- **Conclusão.** É o resultado esperado em câmbio: nesses horizontes, a direção do USD/BRL é praticamente
  imprevisível com estas features. Por isso o painel apresenta uma **probabilidade perto de 50%**, e não um sinal
  operável.

Para comparação, comprar e segurar dólar rendeu 7,6% a.a. (Sharpe 0,54) no período, sem carry.

## O painel

O painel (`app/streamlit_app.py`) foi escrito para quem não é da área. O topo responde em três frases o que é o
projeto, o que ele prevê hoje (▲ sobe / ▼ cai, com a chance) e quanto confiar nele: no teste histórico, nada além de
cara ou coroa. Logo abaixo ficam o aviso de que não é recomendação de investimento e o guia "Como ler este painel".
Depois vêm as seções:

1. A previsão de hoje para 1 e 5 dias úteis: direção em palavra, seta e cor, a chance, selos de previsão retroativa
   ou de data alvo vencida, a explicação do LLM com o selo de verificação e os fatores em frases ("puxou para
   cima/para baixo"). O detalhe técnico fica num expansor.
2. A PTAX recente com as previsões marcadas (acertou, errou ou aguardando).
3. O placar ao vivo, que só conta previsões gravadas a tempo, com o aviso de que poucas previsões não provam nada.
4. "O modelo funciona?": o resultado do backtest em linguagem simples. Tabelas, AUC com IC e teste contra o melhor
   baseline ficam num expansor para leitores técnicos.
5. As notícias classificadas pelo LLM e a qualidade do classificador no golden set.
6. "Como funciona": o diagrama do pipeline e as garantias contra vazamento.
7. Um glossário com uma linha para cada termo técnico, que também aparece nos ícones de ajuda (?) ao longo da página.

Ele não acessa banco nem segredo. Lê os arquivos que o `app/export.py` publica na branch `data`. O schema e os
passos de deploy estão em `app/README.md`.

## Como rodar localmente

Requer Python 3.12. No Linux/macOS, troque `.venv/Scripts/python.exe` por `.venv/bin/python`.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
cp .env.example .env        # FRED_API_KEY (grátis) e, opcional, GEMINI_API_KEY (Google AI Studio, grátis)

.venv/Scripts/python.exe -m ingestion.run_all                                                         # bronze
.venv/Scripts/python.exe -m dbt.cli.main build --profiles-dir dbt --project-dir dbt --target prod    # silver + gold
.venv/Scripts/python.exe -m enrichment.classify_news --limit 500                                     # rótulos das notícias
.venv/Scripts/python.exe -m ml.suite                                                                 # backtest (~10 min)
.venv/Scripts/python.exe -m ml.daily                                                                 # previsão + explicação
.venv/Scripts/python.exe -m app.export                                                               # site_data/
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py                                       # painel
```

Sem `GEMINI_API_KEY`, a explicação sai pelo texto automático e o resto funciona igual.

Testes: `.venv/Scripts/python.exe -m pytest` roda só os testes de unidade, sem rede. `-m network` roda a
integração com as APIs reais.

Cada pasta tem um README com os detalhes: `ingestion/`, `dbt/`, `ml/` (`README.md` e `README_daily.md`) e `app/`.

## Custos: zero

| item | como fica grátis |
|---|---|
| Dados | APIs públicas (BCB, FRED com chave grátis, Yahoo, Google News RSS, GDELT) |
| LLM | Gemini free tier, com orçamento diário conservador (200 requisições/dia), cache por hash e fallback para template. Na rotina diária são cerca de 2 requisições |
| Processamento | GitHub Actions (repositório público). Banco DuckDB em arquivo, sem servidor |
| Painel | Streamlit Community Cloud (plano grátis) lendo arquivos estáticos da branch `data` |

## Limitações

- **O modelo não tem habilidade preditiva** demonstrada (veja acima). O placar ao vivo ainda tem poucas previsões
  e não serve como evidência.
- **Notícias ainda não entram no modelo de ML**: o histórico rotulado começa em nov/2026. O pipeline de ablação
  (`--with-news`) está pronto, mas só vale como evidência com cerca de 1 ano de dias úteis rotulados.
- VIX, Brent e juro de 10 anos vêm do Yahoo (fechamento de D-1). O Brent (`BZ=F`) só existe desde 30/07/2007 e não
  tem ajuste de rolagem.
- O classificador erra mais na classe "neutro" (recall de 21% nos relevantes) e confunde manchetes do tipo "dólar
  sobe" com a direção do real.
- A estratégia do backtest ignora o carry (diferencial de juros, grande no BRL) e assume execução na PTAX.

## Próximos passos

- Acumular notícias rotuladas e rodar a ablação com e sem notícias (mesmos folds e o mesmo teste DM).
- Levar a agregação diária das notícias para o dbt (`silver.news_daily`).
- Prompt v2 do classificador: regra explícita "dólar subiu = real enfraqueceu", um campo para notícias de
  fechamento de mercado e um critério melhor de neutro.
- Testar alvos com mais chance de sinal: volatilidade em vez de direção, ou movimentos grandes.

---

Projeto de portfólio de Engenharia de Dados. Não é recomendação de investimento.
