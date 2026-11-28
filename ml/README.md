# ml/ — baseline ingênuo vs LightGBM (Fase 7)

Classifica a direção do USD/BRL (PTAX venda) em 1 e 5 dias úteis (`target_up_1d`, `target_up_5d`) e, como tarefa
secundária, faz a regressão do retorno (`target_ret_1d`, `target_ret_5d`). A fonte é só a `gold.features_daily`;
nenhuma feature é recalculada aqui.

## Como rodar

```bash
# COMANDO ÚNICO: re-extrai o gold e roda o backtest principal + checagens (sem_brent, sem_vix, sem_fred_diario)
.venv/Scripts/python.exe -m ml.suite

# só o backtest principal, re-extraindo o gold (~280 s numa máquina sem concorrência)
.venv/Scripts/python.exe -m ml.backtest --horizon 1 5 --refresh

# sem re-extrair (usa data/ml/features_daily.parquet)
.venv/Scripts/python.exe -m ml.backtest --horizon 1 5

# sensibilidades
.venv/Scripts/python.exe -m ml.backtest --horizon 1 5 --refit-freq MS --tag mensal       # re-treino mensal
.venv/Scripts/python.exe -m ml.backtest --horizon 1 5 --exclude-features "brent_*" --tag sem_brent
.venv/Scripts/python.exe -m ml.backtest --horizon 1 5 --with-news --tag com_noticias       # ablação (futuro)
.venv/Scripts/python.exe -m ml.report data/ml/metrics_<data>.json --note "ressalva"         # re-renderiza o .md

# previsão da última data do gold (Fase 8)
.venv/Scripts/python.exe -m ml.predict
```

Em Python: `from ml.predict import predict_latest; predict_latest()` devolve um dict JSON-serializável
`{"forecast_date": "AAAA-MM-DD", "horizons": {"1": {...}, "5": {...}}}`. Cada horizonte traz `target_date`,
`prob_up_lightgbm`, `signal` ("alta do USD"/"queda do USD"), `prob_up_logistic`, `base_rate_train`, `n_train`,
`train_last_date`, `lgbm_params` (`num_leaves`, `min_data_in_leaf`, `n_rounds`), `logistic_C`, `top_features`
(`[{feature, gain_share, value}]`, 10 maiores por gain), `features` (lista na ordem do modelo), `contributions`
(`[{feature, value, contrib}]`: SHAP do LightGBM em log-odds para a linha prevista, ordenado por |contrib|),
`contrib_bias` (a soma das contribuições com o bias é o logit de `prob_up_lightgbm`) e `train_data_sha` (sha256 de
`date, target_date, y` e das features das linhas de treino). Com `return_booster=True`, cada horizonte também traz
`booster` (o `lightgbm.Booster` treinado; esse campo não é serializável).

## Dados

- `ml.data.extract_gold()` abre `data/radar.duckdb` em `read_only=True`, numa conexão curta com retry em lock
  (`enrichment.db.duckdb_connect`), e grava `data/ml/features_daily_<AAAAMMDD>.parquet`, a cópia
  `data/ml/features_daily.parquet` e `features_daily_meta.json` (data do extrato, linhas, intervalo, sha256). Todo o
  ML trabalha a partir do extrato. `--refresh` refaz o extrato.
- Linhas usadas: `is_complete` verdadeiro, `date >= 2007-01-01` e alvo não nulo.
- **Features descobertas das colunas do gold** (`ml.data.discover_features`): toda coluna numérica entra, menos as que
  casam com os padrões de `ml/config.py` (`EXCLUDE_PATTERNS`): `target_*`, datas e proveniência (`*_date`,
  `*_reference`, `*_age_days`, `*_days_since_release`), flags (`is_*`) e níveis de preço não estacionários (`ptax_*`,
  `fx_spread`, `dtwexbgs`, `focus_fx_*_median`) e o spread da PTAX em bps (`fx_spread_bps`, microestrutura; ver
  "Resultado"). Se o DE renomear ou acrescentar uma coluna, ela entra sozinha; para
  tirar um grupo, use `--exclude-features "padrão"`. `check_features` falha se uma coluna `target_*` virar feature.

## Desenho do backtest

- **Classes**: no período 2007–2026, 50,0% dos dias são de alta em 1 dia e 50,8% em 5 dias; no teste (2012+),
  50,8% e 53,3%. O desbalanceamento global é pequeno, mas a taxa de alta varia muito por ano (de 33% a 63% no alvo de
  5 dias), e é essa deriva que pune a taxa base.
- **Walk-forward** a partir de 2012-01-01 (treino mínimo de 5 anos, 2007–2011), re-treino trimestral (`QS`; `MS` como
  sensibilidade). Janela **expansiva** (principal) e **rolante de 5 anos** (sensibilidade).
- **Purge**: só entram no treino as linhas cujo `target_date` é anterior ao primeiro dia do bloco de teste, ou seja,
  as h últimas linhas antes do teste saem (1 linha para 1d, 5 para 5d, porque os alvos de 5 dias se sobrepõem). O
  código confere isso em cada fold (`ml/splits.py`) e o relatório mostra o purge aplicado.
- **Tuning só no treino**: a logística (C ∈ {0,00001; 0,0001; 0,001; 0,01; 0,1; 1}), o ridge (α ∈ {1; 10; 100; 1000}) e o LightGBM
  (`num_leaves` ∈ {4, 8} × `min_data_in_leaf` ∈ {100, 400}) são escolhidos em 2 blocos anuais no fim do treino, também
  com purge, por log loss (ou MSE). O LightGBM usa early stopping nesses blocos e é re-treinado no treino inteiro com
  a média das melhores iterações. Regularização forte e fixa: `max_depth=3`, `learning_rate=0.03`, `lambda_l2=10`,
  `feature_fraction=bagging_fraction=0.7`, `max_bin=63`. Imputação e padronização ficam dentro do pipeline,
  ajustadas só no treino. Semente fixa e `deterministic=True`.
- **Baselines** (todos re-estimados em cada fold, só com o treino):
  (a) probabilidade constante = taxa base de alta do treino; (b) random walk: P = 0,5, retorno previsto 0, classe
  majoritária do treino e posição zerada; (c) momentum: sinal de `fx_ret_1d` e de `fx_ret_5d`, com P(alta | sinal)
  estimada no treino; (d) regressão logística (e ridge, na regressão) com features padronizadas.
- **Métricas** no teste empilhado: acurácia, acurácia balanceada, ROC AUC, Brier e log loss, com IC95 por bootstrap
  em blocos circulares de 20 dias úteis (1.000 réplicas, os mesmos índices para todos os modelos). Teste do LightGBM
  contra o melhor baseline (escolhido *ex post* no teste, o que favorece o baseline): diferença de log loss e de Brier
  com bootstrap pareado em blocos e Diebold-Mariano (variância HAC de Newey-West e correção de Harvey-Leybourne-Newbold),
  unilateral. Também por ano e por regime (2015, 2020, 2022–2026).
- **Estratégia**: long/short em USD no sinal, sem alavancagem; no horizonte de 5 dias, cada sinal abre 1/5 da posição
  por 5 dias (tranches sobrepostas). Custo de 3 bps por unidade de mudança de posição (0 e 5 bps como sensibilidade),
  contra buy-and-hold de USD. **Ignora o carry** (diferencial de juros, grande no BRL) e assume execução na PTAX.
- **Importância**: gain médio normalizado nos modelos dos folds e permutação no teste (cada feature embaralhada dentro
  do bloco de teste de cada fold e prevista pelo modelo daquele fold).
- **Sanidade**: alvo de treino embaralhado em cada fold, avaliado contra os rótulos reais do teste; a AUC tem de ficar
  perto de 0,5.

## Artefatos (em `data/ml/`, fora do git)

| arquivo | conteúdo |
|---|---|
| `features_daily_<data>.parquet`, `features_daily.parquet`, `features_daily_meta.json` | extrato do gold |
| `oos_predictions_h{1,5}.parquet` | previsões fora da amostra por data, modelo, janela e execução (`run`: classification, regression, shuffled_target) |
| `fold_log_h{1,5}.csv` | por fold e modelo: datas e tamanho do treino/teste, último `target_date` do treino, hiperparâmetros escolhidos, tempo |
| `metrics_<data>.json`, `metrics_latest.json` | todas as métricas, ICs, testes, importância, configuração e versões |

O relatório versionável fica em `ml/results/backtest_<data>.md`.

## Resultado

Rodada oficial de 27/11/2026 (`python -m ml.suite`). O extrato do gold foi refeito em 28/11 às 02:46 UTC, com sha256
`cfd3815ab966` e as datas reais de 1ª divulgação do FRED para DFF, DGS e VIX (Fase 5.3). São **35 features**:
`fx_spread_bps` saiu (Fase 8.1, ver abaixo) e entrou `focus_fx_month_gap`, que o `de` acrescentou ao gold.
Os relatórios completos estão em:
- `ml/results/backtest_2026-11-27.md` (rodada principal);
- `backtest_2026-11-27_sem_brent.md`, `backtest_2026-11-28_sem_vix.md` e `backtest_2026-11-28_sem_fred_diario.md`
  (sensibilidades; a rodada passou da meia-noite e as duas últimas ficaram com a data de 28/11).

O teste fora da amostra vai de 2012-01-02 a 2026-11 (3.731 dias em 1d, 3.727 em 5d), com 60 re-treinos trimestrais
e treino de 1.105 a 4.799 linhas em 1d (1.101 a 4.795 em 5d). A tabela mostra a janela expansiva, com IC95 por
bootstrap em blocos.

| h | modelo | acurácia | ROC AUC [IC95] | log loss [IC95] | Sharpe @3bps [IC95] |
|---|---|---|---|---|---|
| 1 | (a) taxa base | 0,481 | 0,475 | 0,6937 | −0,49 [−1,00; 0,04] |
| 1 | (b) random walk | 0,481 | 0,500 | 0,6931 | 0 (fica fora) |
| 1 | (c) momentum 1d | 0,514 | 0,498 | 0,6941 | 0,33 [−0,09; 0,79] |
| 1 | (d) logística | 0,504 | 0,504 | 0,6945 | −0,10 [−0,61; 0,45] |
| 1 | LightGBM | 0,513 | 0,518 [0,500; 0,535] | 0,6945 [0,6917; 0,6972] | 0,30 [−0,21; 0,79] |
| 5 | (a) taxa base | 0,498 | 0,461 | 0,6952 | −0,17 [−0,70; 0,37] |
| 5 | (b) random walk | 0,498 | 0,500 | 0,6931 | 0 (fica fora) |
| 5 | (c) momentum 5d | 0,500 | 0,463 | 0,6958 | −0,08 [−0,65; 0,42] |
| 5 | (d) logística | 0,519 | 0,492 | 0,7010 | 0,18 [−0,33; 0,71] |
| 5 | LightGBM | 0,490 | 0,470 [0,438; 0,502] | 0,7025 [0,6958; 0,7093] | −0,15 [−0,69; 0,39] |

No período, comprar e segurar USD rendeu 7,6% a.a. (Sharpe 0,54), sem carry.

**LightGBM contra o melhor baseline**, que é o random walk (P = 0,5) nos dois horizontes e nas duas perdas. A
diferença é a perda do baseline menos a do LightGBM; um valor positivo favorece o LightGBM. O DM é unilateral, com a
correção HLN.

| h | perda | diferença [IC95] | p bootstrap | DM | p DM |
|---|---|---|---|---|---|
| 1 | log loss | −0,00135 [−0,00407; +0,00139] | 0,814 | −0,98 | 0,837 |
| 1 | Brier | −0,00066 [−0,00199; +0,00071] | 0,812 | −0,97 | 0,833 |
| 5 | log loss | −0,00934 [−0,01641; −0,00278] | 0,998 | −2,88 | 0,998 |
| 5 | Brier | −0,00455 [−0,00802; −0,00133] | 0,998 | −2,86 | 0,998 |

- **O LightGBM não bate o melhor baseline em nenhum horizonte.**
  - Em 1 dia há empate estatístico nas probabilidades: log loss de 0,6945 contra 0,6931 do random walk, com o IC95
    da diferença contendo 0.
  - A AUC de 0,518 tem IC95 [0,500; 0,535], que já encosta em 0,5, ou seja, no máximo um sinal de ordenamento muito
    fraco. Esse sinal não vira probabilidade melhor que 50% (log loss e Brier) nem estratégia significativa (Sharpe
    0,30, IC95 contendo 0).
  - Em 5 dias o LightGBM é **significativamente pior** que o random walk. Ele aprende relações de nível de juros e
    inflação que mudam de regime: a AUC fica em 0,358 em 2015 e 0,333 em 2020.
  - A logística também perde para o random walk em 5 dias (log loss 0,7010).
- **Janela rolante de 5 anos:** o LightGBM fica significativamente pior que o random walk nos dois horizontes. A
  diferença de log loss é −0,00278 [−0,00521; −0,00040] em 1d (DM p 0,991) e −0,00921 [−0,01621; −0,00228] em 5d
  (DM p 0,997).
- **Sanidade com alvo embaralhado:** AUC de 0,491 (1d) e 0,516 (5d) para o LightGBM, perto de 0,5 como esperado.
- **`fx_spread_bps` fora do modelo (Fase 8.1).**
  - A diferença entre a PTAX de compra e a de venda é microestrutura (arredondamento das cotações de 4 casas,
    liquidez da janela da PTAX). Não é um motivo para o dólar subir ou cair.
  - No h=5 ela era a 4ª feature por gain (8,2%) e aparecia como "fator" na explicação diária.
  - Agora ela casa com `EXCLUDE_PATTERNS` (`ml/config.py`).
  - A tabela abaixo mostra as três rodadas de 27/11. As duas primeiras usam o extrato anterior do gold (sha
    `8b9d1a4f8e5c`) e isolam só o efeito dessa feature. A terceira é a oficial, com o gold novo (sha
    `cfd3815ab966`) e `focus_fx_month_gap`:

  | h | rodada | features | AUC | log loss | diferença contra o random walk [IC95] | DM p |
  |---|---|---|---|---|---|---|
  | 1 | com `fx_spread_bps` | 35 | 0,522 | 0,6940 | −0,00089 [−0,00345; +0,00163] | 0,761 |
  | 1 | sem `fx_spread_bps` | 34 | 0,521 | 0,6933 | −0,00020 [−0,00269; +0,00237] | 0,563 |
  | 1 | **oficial**: sem `fx_spread_bps`, com `focus_fx_month_gap` | 35 | 0,518 | 0,6945 | −0,00135 [−0,00407; +0,00139] | 0,837 |
  | 5 | com `fx_spread_bps` | 35 | 0,487 | 0,7001 | −0,00691 [−0,01362; −0,00062] | 0,987 |
  | 5 | sem `fx_spread_bps` | 34 | 0,476 | 0,7004 | −0,00727 [−0,01372; −0,00104] | 0,991 |
  | 5 | **oficial**: sem `fx_spread_bps`, com `focus_fx_month_gap` | 35 | 0,470 | 0,7025 | −0,00934 [−0,01641; −0,00278] | 0,998 |

  **O veredito não muda**: em 1 dia há empate com o random walk e em 5 dias o modelo é significativamente pior.
  Nenhuma das duas features carregava sinal útil. Tirar `fx_spread_bps` remove um fator sem sentido econômico da
  explicação. A `focus_fx_month_gap` aparece em 5º lugar na permutação do h=5 (+0,00016 de log loss), um efeito
  desprezível.
- **Sensibilidade às séries cuja disponibilidade foi revista no gold.** A tabela mostra a AUC do LightGBM e a
  diferença de log loss contra o melhor baseline. Todas as rodadas usam o gold novo, sem `fx_spread_bps`.

  | rodada | features | h=1: AUC / diferença [IC95] | h=5: AUC / diferença [IC95] |
  |---|---|---|---|
  | principal | 35 | 0,518 / −0,00135 [−0,00407; +0,00139] | 0,470 / −0,00934 [−0,01641; −0,00278] |
  | `sem_brent` | 33 | 0,521 / +0,00015 [−0,00237; +0,00277] | 0,477 / −0,00794 [−0,01429; −0,00186] |
  | `sem_vix` | 33 | 0,516 / −0,00054 [−0,00304; +0,00212] | 0,475 / −0,00862 [−0,01536; −0,00228] |
  | `sem_fred_diario` | 26 | 0,519 / −0,00040 [−0,00293; +0,00197]¹ | 0,479 / −0,00890 [−0,01617; −0,00281] |

  ¹ Contra a logística, que nesta rodada foi o melhor baseline em 1d (log loss de 0,69312 contra 0,69315 do random
  walk).

  Tirar o Brent, o VIX ou as séries diárias do FRED não muda o veredito: em 1d o empate continua (todo IC contém 0)
  e em 5d o modelo continua significativamente pior.
- **2007 incompleto.** No gold da Fase 5.3, o Brent do Yahoo começa em 30/07/2007.
  - Só 41,4% dos dias de 2007 têm `is_complete`, e o 1º dia usável passa a ser 2007-08-01 (antes era 2007-01-02).
  - Saem 146 linhas, todas de treino: o 1º fold treina com 1.105 linhas em vez de 1.251 em 1d (1.101 em 5d).
  - Isso fica acima do mínimo de 1.000, então nenhum fold se perde (continuam 60 re-treinos) e o período de teste é o
    mesmo.
  - Em relação à rodada provisória (gold 5.2, ainda com `fx_spread_bps`), a AUC de 1d passou de 0,513 para 0,522 e a
    perda de 5d contra o random walk passou de −0,0106 para −0,0069.
  - Essa diferença mistura o gold novo (datas reais do FRED), as 146 linhas a menos e o grid novo da logística. Ela
    não foi isolada por componente. Nenhuma conclusão muda.
- **Grid da logística.** A 1ª rodada escolheu o piso C = 0,001 em 57 de 60 folds, então o grid passou a incluir
  0,0001 e 0,00001. A logística continua preferindo regularização forte. Na rodada oficial, C ≤ 0,001 sai em 54 de
  60 folds em 1d e em 52 de 60 em 5d, e o C = 0,00001 sai em 18 e 26 folds. Ou seja, o melhor modelo linear é quase
  uma constante, o que é coerente com a ausência de sinal.
- **É o resultado esperado em câmbio**: com estas features, a direção do USD/BRL em 1 e 5 dias é praticamente
  imprevisível. O modelo da Fase 8 deve ser apresentado como uma probabilidade perto de 50%, e não como sinal
  operável.

## Notícias: o experimento de ablação

Hoje `enrichment.news_labels` tem 50 rótulos, todos de manchetes publicadas depois da última data do gold, então não
há nenhuma linha de treino com notícia. O pipeline já está pronto (`ml/news.py`, `--with-news`):

1. **Defasagem**: a publicação vai para BRT; itens do Google News com `published_precision = 'date'` (o carimbo
   07:00/08:00 UTC é falso) contam como publicados no fim do dia. Cada notícia vai para o primeiro dia útil D cujo
   corte das 13h (a PTAX) é posterior à publicação e, depois, **mais 1 dia útil de defasagem**: as manchetes de
   fechamento ("dólar fecha em alta") descrevem o próprio dia, inclusive o movimento entre a PTAX de D e o
   fechamento, que faz parte do alvo.
2. **Filtro**: relevância ≥ 0,5 para a contagem e **`confidence` ≥ 0,7** para as features de direção (no eval
   `classify_v1`, a faixa 0,5–0,7 acertou 40% e a faixa ≥ 0,7 acertou 88,6–100%). Sinal alinhado ao alvo:
   `enfraquece_real` = +1 (USD sobe), `fortalece_real` = −1, `neutro` = 0.
3. **Features** (`NEWS_FEATURES`): `news_n_relevant`, `news_dir_mean`, `news_dir_weighted` (peso relevância ×
   confiança) e `news_share_weaken`. Antes da primeira notícia ficam NULL (sem histórico não é "sem notícia").
4. **Ablação**: mesmos folds, mesmas sementes e o mesmo tuning, com e sem as features de notícias
   (`--with-news --tag com_noticias` contra a execução padrão), **restrito ao período com notícias** (o
   `--test-start` passa a ser o início do histórico rotulado mais o treino mínimo). Métrica principal: diferença de
   log loss do LightGBM com e sem notícias, com o mesmo bootstrap em blocos e o DM; secundárias: AUC e a importância
   por permutação das features `news_*`. Só vale como evidência com pelo menos ~1 ano de dias úteis rotulados no
   teste; com menos que isso o IC fica largo demais para concluir qualquer coisa.
5. O lugar definitivo dessa agregação é o dbt (`silver.news_daily`, ver `dbt/README.md`); `ml/news.py` é o protótipo
   e o contrato que o modelo espera.
