# Previsão diária e explicação (Fase 8)

Todo dia útil a rotina prevê a direção do USD/BRL (PTAX de venda) em 1 e 5 dias úteis, grava a previsão, registra o
acerto das previsões antigas cujo resultado já saiu e gera uma explicação curta em PT-BR. A explicação é ancorada nos
dados: o LLM só recebe os números do payload e a resposta passa por uma validação.

```bash
# rotina completa (previsão + desfechos + explicação via Gemini, com fallback Ollama e depois template)
.venv/Scripts/python.exe -m ml.daily

# outras opções
.venv/Scripts/python.exe -m ml.daily --dry-run              # calcula e mostra o payload; não grava nada e não chama o LLM
.venv/Scripts/python.exe -m ml.daily --no-explain           # só previsões e desfechos
.venv/Scripts/python.exe -m ml.daily --date 2026-11-18      # como se fosse 18/11 (usa só o gold até essa data)
.venv/Scripts/python.exe -m ml.daily --provider template    # sem LLM: gera o template só se não houver explicação
                                                            # gravada com o mesmo payload (idempotente; não troca
                                                            # uma explicação do LLM já gravada)
.venv/Scripts/python.exe -m ml.daily --max-llm-calls 2      # teto de requisições ao LLM nesta execução (padrão 4)
```

## Fluxo

1. **Gold**: `gold.features_daily` é lida direto do DuckDB (conexão curta, só leitura, com retry em lock) e cortada em
   `--date`. A data de referência (`as_of_date`) é o último dia do gold. Ela precisa ter `is_complete`.
2. **Previsão**: `ml.predict.predict_latest()` (Fase 7) treina o LightGBM, a logística e a taxa base com todas as
   linhas cujo alvo já era conhecido na PTAX de `as_of_date` (com purge) e prevê os horizontes 1 e 5.
3. **Contribuições (SHAP)**: o próprio `predict_latest()` devolve, por horizonte, as contribuições do LightGBM
   (`pred_contrib=True`, em log-odds, com `bias + soma = logit(prob_up)` conferido), o `contrib_bias`, a lista de
   features e o `train_data_sha` (sha256 das linhas de treino). Valores NaN de feature saem como `null`. O
   `ml/daily.py` só usa esse retorno, sem re-treinar nada.
4. **Gravação**: `forecast.daily_predictions` (insert-only) e depois `forecast.prediction_outcomes`.
5. **Explicação** (`enrichment/explain.py`): payload → cache → LLM → validação → 1 nova tentativa com os erros →
   template. O resultado vai para `forecast.explanations`.

## Tabelas (DuckDB, schema `forecast`)

| tabela | chave | conteúdo |
|---|---|---|
| `daily_predictions` | `as_of_date`, `horizon`, `model_version` | `target_date` (do calendário do gold), `prob_up`, `pred_up`/`pred_label`, baselines ao lado (`base_rate_train`, `baseline_pred_up`, `prob_up_logistic`), `ptax_sell`, `n_train`, `train_last_date`, `train_data_sha`, `features_json`, `lgbm_params_json`, `feature_snapshot` (valor de cada feature em `as_of_date`), `contributions_json` (SHAP por feature, ordenado por \|contrib\|), `contrib_bias`, `top_gain_json`, `created_at_utc` |
| `prediction_outcomes` | igual | quando o `target_ret_{h}d` real aparece no gold: `actual_ret`, `actual_up`, `hit`, `baseline_hit` (taxa base), `logistic_hit`, Brier do modelo, da taxa base e do random walk (0,25), `resolved_at_utc`. Só resolve se o `target_date` gravado ainda bate com o do gold |
| `explanations` | `as_of_date`, `horizon`, `prompt_version` | `headline`, `explanation`, `drivers_json`, `news_refs_json` (os `news_id` reais), `caveat`, `provider`, `model`, `grounded`, `fallback_used`, `from_cache`, `llm_calls`, `attempts_json` (respostas rejeitadas), `payload_json`, `payload_sha`, `model_version`, `prompt_sha` |

- `model_version` = `lgbm_` + sha256 (12 caracteres) de: lista de features, hiperparâmetros e rodadas, sha256 das
  linhas de treino (`train_data_sha`), horizonte e versão do LightGBM. Se o gold mudar (por exemplo, quando DFF, DGS e
  VIX passarem à data real de divulgação do FRED), muda a versão e entra uma linha nova; a antiga fica no histórico.
- **Idempotência**: rodar de novo com o mesmo gold não insere nada (mesma chave), não resolve nada de novo e não chama
  o LLM (a explicação gravada tem o mesmo `payload_sha`). Se o payload mudar, a explicação daquela chave é regravada
  (`INSERT OR REPLACE`). Exceção: se a explicação gravada é um template cuja **última** tentativa falhou por problema
  do provedor (cota, orçamento, teto da execução, sem chave, rede), a próxima execução tenta o LLM de novo, mesmo que
  uma resposta anterior tenha sido rejeitada (ex.: 1ª resposta rejeitada e 2ª tentativa sem cota). Só fica o template
  quando a última tentativa foi uma resposta rejeitada. Assim o template não fica "grudado" no dia.
- `--provider template` não chama o LLM e é idempotente como o resto: se já existe uma explicação gravada com o mesmo
  payload (template ou do LLM), ela fica como está e nada é gravado; o template só é gerado e gravado quando não há
  explicação para a chave ou o payload mudou.
- **Cota diária**: depois de um 429 de cota diária (`error:quota_exhausted` no `call_log`), o provedor não é chamado
  de novo no mesmo dia do Pacífico, nem na classificação nem na explicação; no dia seguinte volta ao normal.
- `--dry-run` não grava no DuckDB, não chama o LLM e não cria o SQLite do cache.

## Regras de ancoragem (grounding)

O payload enviado ao LLM é o único insumo. Ele traz a data de referência, a data alvo, o horizonte, a PTAX, a
previsão, as probabilidades de alta e de queda, a taxa histórica de alta, os 4 fatores com maior \|SHAP\| (rótulo em
PT-BR, valor já formatado, `efeito` = "alta" ou "queda" pelo sinal da contribuição e peso relativo), as notícias e o
aviso de incerteza. Não há chave, hash nem `news_id` real no payload: as notícias vão como `n1..nK`.

A resposta precisa passar pelo schema Pydantic (`headline`, `explanation`, `drivers` [{feature, valor, efeito}],
`news_refs`, `caveat`) e por `validate_explanation`:

1. Todo número e toda data de `headline`, `explanation` e `caveat` precisa existir no payload. A comparação aceita
   vírgula ou ponto e arredondamento para menos casas (2,37 → 2,4), mas nunca para inteiro (2,37 → 2 é rejeitado).
   Com sinal explícito no texto (`+`, `-`, `−`), o sinal precisa ser o do payload ("+2,37%" não passa se o payload
   diz "-2,37%"); sem sinal, compara-se o valor absoluto ("queda de 2,37%").
   Datas (`dd/mm`, `dd/mm/aaaa` ou por extenso, "26 de novembro" e "26 de novembro de 2026") precisam bater com uma
   data do payload. O dia, o mês e o ano de uma data **não** viram números válidos (o 02/01/2012 do aviso não pode
   validar um "2%"), e o ano só vale como parte de uma data: "em 2026" sozinho é rejeitado.
   Algarismos de ids e nomes técnicos não contam como fato, nem no payload nem no texto ("fx_dist_ma63", "n1").
2. Cada driver precisa ser um fator do payload (nome técnico ou rótulo), com o `valor` copiado exatamente e o mesmo
   `efeito`; no mínimo 3, sem repetição.
3. Todo `news_refs` precisa ser um id do payload, sem repetição.
4. A probabilidade precisa aparecer na manchete ou no texto, e do lado certo: na mesma frase, a palavra de direção
   mais próxima da probabilidade de alta tem de ser de alta ("alta", "subir", "para cima"...) e a da probabilidade de
   queda, de queda ("queda", "cair", "para baixo"...). A manchete e o texto são verificados separadamente. As frases
   são separadas por `.`, `!`, `?` e `;`; o `:` não separa ("Dólar em queda: 52,5% de chance" passa).
5. Nomes técnicos ou de campos do JSON (`probabilidade_queda`, `fx_ret_1d`, `FX_RET_1D`) não podem aparecer na
   manchete nem no texto.
6. O `caveat` é sempre o texto fixo do código. Se o LLM parafrasear, o texto fixo substitui o dele.

Se a validação falhar, há **uma** nova tentativa com a lista de erros no prompt. Se falhar de novo, ou se o provedor
não puder ser usado (sem chave, cota, orçamento ou teto da execução), sai a **explicação template**, determinística e
montada só com o payload. Ou seja, sempre há explicação. `grounded` e `fallback_used` ficam gravados. O template
nunca corta o texto: cada título de notícia é encurtado a 120 caracteres numa fronteira de palavra, e só entram os
títulos que cabem no limite de 1.000 caracteres.

**Cache**: SQLite `data/llm_cache/llm_cache.sqlite`, tabela `explain_cache`, chave sha256(payload | modelo | versão do
prompt | sha do prompt). Só entra resposta validada. As chamadas entram no mesmo `call_log` da classificação, então o
orçamento diário do Gemini (`GEMINI_DAILY_BUDGET`, dia do Pacífico) é compartilhado com ela. Há ainda o teto por
execução (`--max-llm-calls`, padrão 4 = 2 horizontes × 2 tentativas).

**Aviso de incerteza**: vem do resultado real da Fase 7 (`data/ml/metrics_latest.json`): o período do teste, o número
de dias, a acurácia do LightGBM e o veredito contra o **melhor baseline real** daquele horizonte, descrito para leigos
(ex.: "o palpite fixo de 50% (cara ou coroa)", "repetir a direção do último dia"). Sem o arquivo, entra um aviso
genérico.

## Notícias no payload

Entram as notícias de `enrichment.news_labels` (`classify_v1`) com `confidence >= 0,7` e `relevance >= 0,7`,
**disponíveis até `as_of_date`**, pela mesma regra de `ml/news.py`. A publicação vai para BRT; item do Google com
`published_precision = 'date'` (o carimbo 07:00 é falso) conta como publicado no fim do dia. A notícia vai para o 1º
dia útil cujo corte das 13h (PTAX) é posterior à publicação e, depois, **+1 dia útil** (as manchetes de fechamento
descrevem o próprio dia). Entram as que caem nos últimos 5 dias úteis até `as_of_date`, no máximo 5, ordenadas por
relevância × confiança. Notícia publicada depois de `as_of_date` nunca entra.

Em 27/11/2026, os 50 rótulos existentes são de manchetes publicadas na noite de 26/11 (BRT). Elas só ficam
disponíveis em 30/11, então a previsão de 26/11 sai sem notícias, como deve ser.

## O que a Fase 9 (GitHub Actions) precisa rodar, em ordem

1. Ingestão (`python -m ingestion.run_all`): bronze de preços, macro e notícias.
2. `dbt build --target prod` (silver e gold). A previsão só faz sentido com o gold do dia já reconstruído.
3. Classificação das notícias novas (`python -m enrichment.classify_news --since <D-3>`): os rótulos alimentam as
   explicações dos dias seguintes. Saída **2** = parou antes do fim (cota, orçamento ou sem provedor) com notícias
   sem rótulo; os rótulos obtidos ficam gravados e o resto vai na próxima execução. No workflow, trate o 2 como aviso
   (não falha), por exemplo `python -m enrichment.classify_news --since <D-3> || [ $? -eq 2 ]`.
4. `python -m ml.daily`: previsão de 1 e 5 dias, desfechos e explicação. O passo resolve sozinho os acertos das
   previsões anteriores cujo alvo saiu.
5. Publicar o banco (ou um extrato das tabelas `forecast.*`) para o painel da Fase 10.

Os passos escrevem no mesmo `data/radar.duckdb` e precisam rodar **em sequência** (um escritor por vez). Secrets:
`GEMINI_API_KEY` (opcional: sem ela a explicação sai pelo template) via `${{ secrets.GEMINI_API_KEY }}`. No runner não
há Ollama: use `LLM_FALLBACK_OLLAMA=false` ou `--no-fallback` para evitar a tentativa de conexão. O backtest (Fase 7)
não roda todo dia. O `metrics_latest.json` (que alimenta o aviso) precisa estar disponível no runner, então é preciso
versionar uma cópia ou rodar o backtest num job semanal. Custo por dia: em média 2 requisições ao Gemini (no máximo
4); cerca de 40 s de CPU para os dois horizontes.
