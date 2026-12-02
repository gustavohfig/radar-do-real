# app/ — painel público (Fase 10)

Duas peças, separadas de propósito:

- `app/export.py` lê o DuckDB (só leitura, conexão curta com retry em lock), o `data/ml/metrics_latest.json` e o
  `eval/results/llm_eval_classify_v1.json`, e grava arquivos pequenos em `site_data/`. Roda no GitHub Actions
  (Fase 9), que publica `site_data/` na branch `data`.
- `app/streamlit_app.py` é o painel. Não abre banco nem lê segredo: baixa os arquivos de `RADAR_DATA_URL` e, se a
  URL falhar, usa a pasta local `site_data/`. Assim ele roda na sua máquina hoje e no Streamlit Community Cloud
  depois do deploy.

```bash
.venv/Scripts/python.exe -m app.export                      # grava site_data/ (padrão: --db data/radar.duckdb --out site_data)
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

Opções do export: `--db`, `--out`, `--metrics` (padrão `data/ml/metrics_latest.json`) e `--eval` (padrão
`eval/results/llm_eval_classify_v1.json`).

## Garantias do export

- **Idempotente.** Com as mesmas entradas, os arquivos saem byte a byte iguais e nem são regravados. O
  `generated_at_utc` do `latest.json` vem dos dados (o `created_at_utc` mais novo da previsão ou da explicação), não do
  relógio. O `meta.json` só troca o `exported_at_utc` quando o `content_sha256` muda.
- **Escrita atômica**: cada arquivo vai para um `.tmp` e depois é renomeado.
- **Sem segredos**: não lê `.env` e só exporta colunas públicas (sem `payload_json`, sem `attempts_json`, sem
  hashes de prompt).
- **Banco incompleto não quebra nada.** Tabela ausente vira arquivo vazio ou campo `null`. Se o
  `metrics_latest.json` não existir (runner sem o arquivo) e o `site_data/backtest.json` anterior estiver válido,
  o anterior é mantido.

## Schema do `site_data/` (`schema_version = 1`)

Datas são `AAAA-MM-DD`. Instantes estão em UTC, no formato `AAAA-MM-DDTHH:MM:SSZ`. Probabilidades vão de 0 a 1.

### `latest.json`: a previsão mais recente

| campo | tipo | conteúdo |
|---|---|---|
| `schema_version` | int | 1 |
| `generated_at_utc` | str | instante mais novo entre a previsão e a explicação exportadas |
| `as_of_date` | str | data de referência (último dia do gold) |
| `ptax_sell` | float | PTAX de venda em `as_of_date` |
| `horizons` | obj | chaves `"1"` e `"5"` (dias úteis) |

Cada `horizons[h]` é a linha **atual** do `as_of_date` mais recente em `forecast.daily_predictions`. A linha atual é
a do modelo que usa o mesmo conjunto de features do backtest oficial (`config.features` do `metrics_latest.json`).
Se nenhuma linha daquele dia usar esse conjunto, vale a gravada por último (`created_at_utc`).

| campo | conteúdo |
|---|---|
| `horizon`, `as_of_date`, `target_date`, `model_version` | chave e data alvo (calendário do gold) |
| `prob_up`, `prob_down` | P(alta do USD) do LightGBM e 1 − P |
| `pred_up`, `pred_label` | classe prevista (`"alta do USD"` / `"queda do USD"`) |
| `base_rate_train`, `baseline_pred_up`, `prob_up_logistic` | baselines ao lado (taxa base do treino, classe dela, logística) |
| `ptax_sell`, `n_train`, `train_last_date`, `created_at_utc` | contexto do treino |
| `model_matches_backtest` | `true` se as features da previsão são as do backtest oficial, `false` se diferem, `null` se não dá para saber |
| `feature_diff` | `{extra: [...], missing: [...]}`: as features a mais e a menos em relação ao backtest (`null` se não dá para saber). Quando há diferença, o painel mostra um aviso |
| `is_retroactive` | igual à coluna do `history.parquet` |
| `explanation` | `null` ou o objeto abaixo |

`explanation` (de `forecast.explanations`, mesma data e horizonte, preferindo o mesmo `model_version`):
`headline`, `text`, `drivers` (`[{feature, label, valor, efeito, weight}]`, em que `weight` é o `peso_no_modelo` do payload (ex.: "15%", ou null) e `label` é o rótulo em PT-BR do payload
ancorado e `efeito` vale "alta" ou "queda"), `news_refs` (os `news_id` reais), `caveat` (aviso fixo de incerteza),
`provider`, `model`, `grounded` (passou na validação), `fallback_used` (texto automático por template),
`prompt_version`, `model_version` e `created_at_utc`.
O painel mostra o selo **"explicação verificada"** quando `grounded && !fallback_used` e **"texto automático"**
nos outros casos.

### `history.parquet`: previsões e desfechos

Uma linha por (`as_of_date`, `horizon`, `model_version`) de `forecast.daily_predictions`, com `LEFT JOIN` em
`forecast.prediction_outcomes`.

| coluna | tipo | conteúdo |
|---|---|---|
| `as_of_date`, `target_date`, `train_last_date` | date | |
| `horizon` | int32 | 1 ou 5 |
| `model_version`, `pred_label` | str | |
| `prob_up`, `prob_up_logistic`, `base_rate_train`, `ptax_sell` | float64 | |
| `pred_up`, `baseline_pred_up` | bool | |
| `n_train` | int32 | |
| `created_at_utc`, `resolved_at_utc` | timestamp (UTC sem fuso) | |
| `actual_ret` | float64 | retorno real da PTAX até `target_date` (nulo se ainda não saiu) |
| `actual_up`, `hit`, `baseline_hit`, `logistic_hit` | boolean (anulável) | desfecho e acertos |
| `brier_model`, `brier_base_rate`, `brier_random_walk` | float64 | Brier de cada um (o random walk é sempre 0,25) |
| `model_matches_backtest` | boolean (anulável) | as features da previsão são as do backtest oficial |
| `is_current` | bool | uma linha por dia e horizonte: a do modelo do backtest se existir, senão a gravada por último. O painel só usa estas |
| `live_deadline` | date | 1º dia útil BR depois de `as_of_date` (`silver.calendar_br`; sem a tabela, o próximo dia de semana) |
| `is_retroactive` | bool | `created_at_utc` convertido para BRT **não** é anterior às 13h de `live_deadline`, a hora em que sai a PTAX que é o alvo do h=1 (mesma âncora da `available_date` do dbt; `ml.news.CUTOFF_HOUR_BRT`). Ou seja, a previsão não foi publicada a tempo. O painel tira essas linhas do placar e do Brier e as mostra à parte |
| `resolved` | bool | `hit` não nulo |

### `ptax.parquet`: série para o gráfico

`date` (date), `ptax_sell`, `ptax_buy` (float64), vindos de `silver.bcb_ptax`. Cobre os 3 últimos anos antes da
última observação, sem as linhas `is_dec31_repeat`.

### `backtest.json`: resumo do `metrics_latest.json`

- Topo: `available` (false se não havia métricas), `source_file`, `run_date`, `extract_sha256` (12 caracteres),
  `extract_max_date`, `test_start`, `refit_freq`, `cost_bps`, `n_boot`, `block_len`, `n_features`, `features`,
  `versions`, `notes`.
- `horizons["1"|"5"]` (janela expansiva): `n_test`, `test_first`, `test_last`, `share_up_test`, `n_folds`;
  `models` (`[{model, label, accuracy, accuracy_ci95, roc_auc, roc_auc_ci95, brier, brier_ci95, log_loss,
  log_loss_ci95, ann_return_3bps, sharpe_3bps, sharpe_3bps_ci95}]`); `buy_and_hold` (`ann_return`, `sharpe`,
  `sharpe_ci95`); `vs_best` e `rolling_vs_best` (por perda, `log_loss` e `brier`: `baseline`, `baseline_label`,
  `baseline_loss`, `model_loss`, `diff` = baseline − LightGBM, `diff_ci95`, `p_bootstrap`, `dm_stat`, `p_dm`,
  `verdict` ∈ {`melhor`, `pior`, `empate`} pelo IC95 da diferença); `sanity_shuffled_auc`; `top_features` (10 por
  gain, com a permutação); `summary_pt` (a conclusão em uma frase).
- `classifier_eval`: a qualidade do classificador de notícias no golden set (`model`, `prompt_version`,
  `n_items`, `fields.{direction_brl_relevant, direction_brl_all, topic, relevance_bin, horizon}.{n, accuracy,
  f1_macro}`, `calibration` por faixa de confiança, `noise_recall` e `numbers_grounded_rate`).

### `news.parquet`: últimas notícias rotuladas

São as 200 mais recentes, por `published_at_utc`, de `enrichment.news_labels` (o rótulo mais novo de cada notícia)
com `JOIN` em `bronze.news`. Colunas: `news_id`, `published_at_utc`, `published_precision`, `title`, `publisher`,
`domain`, `url` (só `http(s)://`; outro esquema vira nulo), `source`, `topic`, `direction_brl`, `confidence`, `relevance`, `horizon`, `rationale`,
`prompt_version`, `provider`, `model`, `labeled_at_utc`, `eligible` (confiança ≥ 0,7 e relevância ≥ 0,7, o mesmo
filtro do payload da explicação) e `used_in_explanation` (o `news_id` aparece nos `news_refs` do `latest.json`).

### `meta.json`

`schema_version`, `exported_at_utc`, `content_sha256` (hash dos outros arquivos, das fontes e das contagens),
`files.{nome}.{sha256, bytes, rows}`, `sources` (última data ou carga por fonte: `ptax_last_date`,
`gold_last_date`, `bcb_sgs_loaded_at_utc`, `focus_loaded_at_utc`, `fred_loaded_at_utc`, `yahoo_loaded_at_utc`,
`news_last_published_utc`, `news_loaded_at_utc`, `labels_last_utc`, `predictions_last_utc`, `outcomes_last_utc`,
`backtest_run_date`) e `counts` (linhas por tabela e contagens do export).

Mudança incompatível no schema: suba `SCHEMA_VERSION` em `export.py` **e** em `streamlit_app.py`. O painel avisa
quando as versões diferem.

## Painel

- Fonte dos dados: `RADAR_DATA_URL` (em `st.secrets` ou variável de ambiente), com padrão
  `https://raw.githubusercontent.com/gustavohfig/radar-do-real/data/site_data`. O HTTP tem timeout de 8 s e 2
  tentativas com backoff. Um 404 cai direto para o `site_data/` local. Os dados ficam em cache
  (`st.cache_data`, ttl de 30 min).
- Se a URL remota falhar no `meta.json`, todos os arquivos vêm da pasta local, sem uma nova tentativa por
  arquivo. O rodapé mostra a origem de cada arquivo.
- Texto vindo do LLM ou do RSS é mostrado como texto literal: Markdown, LaTeX (`R$ … R$`) e HTML são escapados.
  Manchetes e links só aparecem em `st.dataframe`.
- Público-alvo: qualquer pessoa. O topo (`hero`) responde em três frases curtas "O que é isto?", "O que ele diz
  hoje?" (▲ SOBE / ▼ CAI e a chance; se a data alvo já passou, vira "a previsão mais recente… dizia") e "Dá para
  confiar?" (frase tirada do veredito e do `baseline_label` do melhor baseline no `backtest.json`, nunca
  fixa no código; o random walk é chamado de "cara ou coroa"). Logo abaixo: o aviso "Não é
  recomendação de investimento" e o expansor "Como ler este painel" (o que é 53%, por que ~50% é o esperado, ao
  vivo × retroativa, atualização nos dias úteis, normalmente à noite, com o aviso de que o GitHub às vezes atrasa).
- Direção sempre em palavra + seta + cor (laranja = sobe, azul = cai), nunca só cor. Acertou/errou usam verde ✔ e
  vermelho ✘, também com ícone e palavra.
- Seções: a previsão de hoje (cartão por horizonte com selos "previsão retroativa" e "a data alvo já passou", a
  manchete da explicação com selo de verificação (texto longo num expansor) e os fatores em frases "puxou para cima/para baixo" com o peso; tabela técnica
  num expansor), o gráfico da PTAX com as previsões, os acertos ao vivo (só previsões publicadas a tempo; com 0
  resolvidas aparece um `st.info`, com 1 a 29 o aviso de amostra pequena; as retroativas ficam à parte), "O modelo
  funciona?" (resumo em linguagem simples por horizonte, calculado do `backtest.json`, comparando a acurácia com
  "chutar sempre a direção mais comum no período de teste" via `share_up_test`; tabelas, AUC com IC95 e
  LightGBM contra o melhor baseline com DM num expansor), as notícias com a qualidade do classificador, "Como
  funciona" e um glossário. Os termos técnicos têm tooltip (`help=`) com a mesma definição do glossário (`HELP`).
- Tema: `app/.streamlit/config.toml`, ao lado do entrypoint. O Streamlit lê esse arquivo como config "do script"
  qualquer que seja a pasta de onde o app roda (local ou Community Cloud, que roda da raiz do repo) e ele tem
  prioridade sobre um `.streamlit/config.toml` na raiz. Define claro e escuro (o leitor escolhe no menu), fonte sem
  serifa no texto e serifada nos títulos (Google Fonts) e as cores `orange`/`blue` usadas para sobe/cai.
- Dependências só do painel: `app/requirements.txt` (streamlit, plotly, pandas, pyarrow). O Streamlit Cloud
  usa o arquivo que está na pasta do entrypoint antes do da raiz.

## Deploy no Streamlit Community Cloud (grátis; o dono faz o login)

1. Garanta que a branch `data` já tenha `site_data/` (1ª execução do workflow diário da Fase 9). Confira em
   `https://raw.githubusercontent.com/gustavohfig/radar-do-real/data/site_data/meta.json`.
2. Entre em <https://share.streamlit.io> com a conta do GitHub `gustavohfig` e autorize o acesso ao repositório.
3. **Create app → Deploy a public app from GitHub**: repositório `gustavohfig/radar-do-real`, branch `main`,
   arquivo `app/streamlit_app.py`. Escolha uma URL, por exemplo `radar-do-real.streamlit.app`.
4. Em **Advanced settings**, selecione Python **3.12**. Não há segredo para cadastrar. Para apontar para outra
   origem dos dados, cadastre `RADAR_DATA_URL = "https://..."` em *Secrets*.
5. Clique em **Deploy**. O app reinicia sozinho a cada push na `main`. Os dados novos aparecem em até 30 min depois
   da publicação na branch `data` (ttl do cache) ou na hora, com *Clear cache* no menu do app.
6. Troque o placeholder do link do painel no `README.md` da raiz pela URL final.

O app do plano grátis dorme depois de alguns dias sem visita. A primeira visita depois disso leva uns 30 s para
acordar.
