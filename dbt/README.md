# dbt/ — camadas silver e gold (dbt-duckdb)

Transforma o bronze do DuckDB (`data/radar.duckdb`, schema `bronze`) em:

- **`silver`**: um modelo por fonte, com tipos, nomes claros, dedupe, unidades e as regras de limpeza de `ingestion/README.md` ("Regras para o silver"). Cada linha que vai para o gold traz a sua **`available_date`**, ou seja, o primeiro dia útil BR em que o dado já era público no momento da PTAX.
- **`gold.features_daily`**: uma linha por dia útil BR, só com informação disponível até a PTAX de D, e com os alvos de 1 e 5 dias úteis à frente.

## Como rodar

Na raiz do repositório, com o Python do `.venv`:

```bash
# desenvolvimento: aponta para um snapshot (data/dev_snapshot.duckdb), sem disputar o lock do banco principal
.venv/Scripts/python.exe -m dbt.cli.main build --profiles-dir dbt --project-dir dbt --target dev

# banco principal (data/radar.duckdb): precisa que nenhum outro processo esteja escrevendo
.venv/Scripts/python.exe -m dbt.cli.main build --profiles-dir dbt --project-dir dbt --target prod

# freshness das sources (loaded_at do bronze)
.venv/Scripts/python.exe -m dbt.cli.main source freshness --profiles-dir dbt --project-dir dbt --target prod
```

- O `profiles.yml` fica em `dbt/` e não tem segredos. Os caminhos são relativos à pasta de onde o dbt é chamado (a raiz) e podem ser trocados por `RADAR_DUCKDB_PATH` (prod) e `RADAR_DUCKDB_DEV_PATH` (dev).
- O DuckDB aceita **um único processo escritor**. Se a ingestão estiver rodando, o `--target prod` falha com "arquivo já está sendo usado por outro processo"; é só esperar e repetir. Para gerar o snapshot de dev, copie `data/radar.duckdb` para `data/dev_snapshot.duckdb` enquanto o banco não estiver sendo escrito (`data/` é ignorado pelo git).
- O `dbt build` roda seeds, modelos e testes na ordem do DAG. A sessão usa `TimeZone = America/Sao_Paulo`.
- Não há pacotes externos (sem `dbt deps`): `accepted_range` e `unique_combination` são testes genéricos próprios, em `tests/generic/`.

## Linhagem

```
bronze.bcb_sgs ──┬─ silver.calendar_br  ◄── seed br_holidays (só para o futuro)
                 ├─ silver.bcb_ptax ───────────────────────────────┐
                 ├─ silver.bcb_selic_target ──┐                    │
                 ├─ silver.bcb_rates_daily ───┤                    │
                 ├─ silver.bcb_ipca ──────────┼────────────────────┤
                 └─ silver.bcb_reserves       │ (ainda sem uso)    │
bronze.fred ────── silver.fred ───────────────┤   (silver.fred também lê bronze.fred_first_release)
bronze.yahoo ───── silver.yahoo_daily ────────┴─ gold.int_series_long ─┤
bronze.yahoo_intraday ── silver.yahoo_intraday (ainda sem uso)        ├─ gold.features_daily
bronze.bcb_focus ─ silver.bcb_focus ────────── gold.int_focus_daily ──┘
```

Todos os modelos de silver dependem de `silver.calendar_br` para calcular a `available_date` (o "próximo dia útil BR").
Os intermediários `gold.int_*` são views; o resto são tabelas.

## Contratos

Os contratos (grão, chave, colunas e tipos) estão em `models/silver/_silver.yml` e `models/gold/_gold.yml`, com `contract: enforced: true`: se uma coluna mudar de nome ou de tipo, o build falha. Resumo:

| modelo | grão / chave | observações |
|---|---|---|
| `silver.calendar_br` | 1 linha por dia corrido, de 1994-07-01 a 31/12 do último ano do seed; `date` | `is_business_day`, `business_day_seq` (D+k = seq + k), `is_projected` |
| `silver.bcb_ptax` | 1 por data publicada (≥ 1994-07-01); `date` | `ptax_sell`, `ptax_buy`, `spread`, `spread_bps`, flags `is_regime_start_outlier` e `is_dec31_repeat` |
| `silver.bcb_selic_target` | 1 por dia corrido; `date` | meta Selic, % a.a. Datas futuras descartadas |
| `silver.bcb_rates_daily` | 1 por dia útil (≥ 1994-07-01); `date` | Selic efetiva % a.d. (11) e % a.a. (1178); CDI % a.d. (12) e anualizado `((1+d/100)^252-1)*100` |
| `silver.bcb_ipca` | 1 por mês de referência; `ref_month` | variação mensal, acumulado de 12 meses (composto), `release_rule_date` |
| `silver.bcb_reserves` | 1 por data; `date` | reservas em US$ mi (ainda fora do gold) |
| `silver.bcb_focus` | 1 por (dataset, bulletin_date, reference, calc_base) | `bulletin_date` = `Data` do Olinda; `reference_year`, `reference_month` e `meeting_*` já parseados |
| `silver.fred` | 1 por (series_id, obs_date) | `value` NULL quando a fonte manda "."; `release_date`, `release_source` (alfred | rule), `availability_rule`, `first_seen_at` e `first_seen_available_date` (piso de `available_date`) |
| `silver.yahoo_daily` | 1 por (ticker, date) | barras ruins removidas e a barra do dia corrente da bolsa (parcial) descartada no build |
| `silver.yahoo_intraday` | 1 por (ticker, interval, ts_utc) | mesmos filtros (ainda fora do gold) |
| `gold.features_daily` | 1 por dia útil BR com PTAX publicada; `date` | 76 colunas: features, colunas de proveniência/idade, `is_complete` e alvos |

## Calendário de dias úteis (`silver.calendar_br`)

- **Histórico** (até a última PTAX): dia útil = dia com PTAX publicada (SGS 1). Essa é a definição operacional do dia útil de câmbio: não exige manter uma lista de feriados para o passado e acompanha as mudanças de lei automaticamente (a Consciência Negra, por exemplo, virou feriado nacional em 2024).
- **Exceção do 31/12**: quando a PTAX de 31/12 só repete a do dia útil anterior (23 de 29 casos; todos desde 1996, menos 1998), não houve fixing novo. O dia sai do calendário de dias úteis (`is_dec31_repeat`) para não gerar um retorno zero falso, e o retorno seguinte vai de 30/12 a 02/01.
- **Futuro** (depois da última PTAX): dia de semana, fora do seed `br_holidays` e diferente de 31/12. O seed traz os feriados que suspendem a PTAX de 2023 a 2028: os fixos, mais Carnaval (segunda e terça), Sexta-feira Santa e Corpus Christi, calculados pela data da Páscoa.
- **Por que projetar o futuro**: o alvo de +5 dias precisa de uma data. O `target_date_1d`/`target_date_5d` de hoje já aponta para o dia útil certo (ex.: pula o Natal), e o ML e o app conseguem rotular a previsão sem reimplementar o calendário. O valor do alvo continua NULL enquanto a PTAX não sai.
- **Validação do seed**: `assert_holiday_seed_matches_ptax_history` confere, para 2023 até hoje, que um dia de semana não tem PTAX se e somente se ele está no seed. `assert_calendar_covers_future` falha quando restam menos de 10 dias úteis projetados, ou seja, quando é hora de acrescentar um ano ao seed (antes de 2029).

## Regras de disponibilidade (sem vazamento)

**Âncora de decisão:** a PTAX de D, por volta das 13h BRT. Uma feature de D só pode usar um número que já era público nesse momento. Todo modelo de silver calcula uma `available_date`, e o gold faz um *as-of join* `available_date <= D`. **Nenhuma série é juntada pela data da observação.**

| série | `available_date` | na prática |
|---|---|---|
| PTAX (SGS 1/10813) | a própria data | D |
| Meta Selic (432) | a própria data (a mudança vale no dia seguinte ao Copom, decidida na véspera à noite); datas futuras descartadas | D |
| Selic efetiva (11/1178), CDI (12) | 1º dia útil BR > data (a taxa do dia só sai depois do fechamento) | D-1 (CDI costuma vir D-2) |
| IPCA (433) | 1º dia útil BR ≥ dia 15 de M+1 (o IBGE divulga por volta do dia 8 a 12; usamos uma regra conservadora porque o bronze não tem a data exata) | mês M a partir de ~15/M+1 |
| Focus | 1º dia útil BR ≥ segunda-feira da semana seguinte a `Data` (o boletim sai na segunda, ~8h25, com as estatísticas até a sexta; se a segunda for feriado, sai no dia útil seguinte). Um `Data` de sábado cai na semana ISO da segunda anterior, então também fica para a segunda seguinte, sem duplicar a linha | boletim da semana anterior |
| DFF, DGS2 (FRED) | 1º dia útil BR > `release_date`, com `release_date = max(regra, 1ª vintage estrita)`. Regra (`daily_us`): 2º dia útil dos EUA depois da observação. 1ª vintage: `bronze.fred_first_release` (ALFRED, `output_type=4`), que só conta se `obs_date < vintage ≤ obs_date + 30`. A vintage só pode **atrasar** a data, nunca adiantar | idade ≥ 3 dias; mediana 3 (DFF) e 5 (DGS2) |
| DTWEXBGS (FRED, H.10) | igual, com a regra `weekly_h10`: segunda depois da semana da observação, ou terça se for feriado nos EUA | idade ≥ 4; mediana 6 |
| ^VIX → `vix`, BZ=F → `brent_*`, ^TNX → `dgs10` (Yahoo) | 1º dia útil BR > data do pregão. A Cboe fecha às 15h15 CT e a ICE liquida o Brent às 19h30 de Londres: tudo sai depois da PTAX do próprio dia e muito antes da PTAX do dia útil seguinte | D-1 |
| DX-Y.NYB, EWZ, ^BVSP (Yahoo) | 1º dia útil BR > data (NY fecha às 17h ET; a B3, às 17h/18h BRT, as duas depois da PTAX) | D-1 |
| VIXCLS, DCOILBRENTEU, DGS10, DEXBZUS (FRED) | continuam no `silver.fred`, com a mesma regra, mas **não entram no gold** | — |

**Por que a data do ALFRED não basta** (Fase 5.3). A 1ª vintage (`realtime_start`) é metadado do FRED, não a hora da publicação:

- 3.081 observações do VIX têm a 1ª vintage **no mesmo dia** da observação. Em 33 feriados dos EUA, a vintage cai no dia útil **anterior** (Labor Day 2026-09-07 → 2026-09-04). O nosso próprio bronze contradiz o ALFRED: o arquivo do VIX baixado em 26/11 às 20h37 CT só ia até 24/11, mas o ALFRED diz que o de 25/11 saiu em 25/11.
- O Brent (8 casos, ex.: 2012-12-26 e 2020-04-01) e DGS10/DGS2/DFF (01–02/04/2015) também têm vintage no mesmo dia ou antes da observação, o que é impossível.
- O ALFRED corta o `realtime_start` no início da janela pedida, e a ingestão pede janelas anuais. Uma data antecipada para 1º de janeiro viraria "mesmo dia".

Por isso o desenho mudou:

1. As séries de mercado vêm de **preços de fechamento observáveis** (Yahoo), com a mesma regra D-1 de DXY, EWZ e Ibovespa.
2. As séries que ficam no FRED usam a **data mais conservadora** entre a regra de calendário e a vintage estrita (`greatest`). Uma vintage no mesmo dia, anterior à observação ou cortada pela janela fica abaixo da regra e não muda nada.

Em 27/11/2026, a vintage atrasou a data em relação à regra em 845 observações do DFF, 226 do DGS2 e 14 do DTWEXBGS. Nenhuma `release_date` ficou antes da regra.

**Atraso da 1ª vintage do ALFRED** (`first_release_date - obs_date` em dias corridos, só para referência):

| série | ALFRED desde | mediana | p95 | máx. |
|---|---|---|---|---|
| DGS10 / DGS2 | 2005-06 | 1 | 4 | 9 |
| DFF | 2005-06 | 2 | 4 | 9 |
| VIXCLS | 2010-11 | 0 (não confiável) | 2 | 5 |
| DCOILBRENTEU | 2011-04 | 6 | 8 | 15 |
| DTWEXBGS | 2019-02 | 5 | 7 | 10 |

- **Feriado nos EUA**: é um dia de semana em que o DGS10 veio "." ou não veio, dentro do histórico do DGS10 (de 1962 até a última data). Fora dele, todo dia de semana conta como útil.
- **Auditoria independente (`first_seen_at`)**: `ingestion/fred_first_seen.py` grava em `bronze.fred_first_seen` a 1ª vez que a **nossa** ingestão baixou cada observação com valor. A hora vem do metadata do JSON bronze, e a tabela é só de inserção. É um limite superior da publicação que não depende do FRED.
  - O `silver.fred` expõe a coluna `first_seen_at`. O teste `assert_fred_first_seen_before_available` reprova se `available_date` < 1º dia útil BR depois da data (BRT) do 1º download, para observações datadas a partir de `first_seen_audit_start` (2026-11-28).
  - O histórico anterior só fica registrado, porque foi todo visto pela 1ª vez no backfill de 26/11/2026.
  - **Piso no modelo (pós-Fase 8)**: para essas mesmas observações, `available_date = max(1º dia útil BR > release_date, first_seen_available_date)`, em que `first_seen_available_date` é o 1º dia útil BR depois da data (BRT) do nosso 1º download. O valor só é usado depois que **nós** o vimos. Antes, como a tabela é só de inserção, uma rotina que não rodasse 2 dias depois de uma divulgação (incidente no GitHub, cron desligado) deixava `first_seen_at` tardio e reprovava o build **para sempre**. Agora o atraso vira só idade maior no gold (`dff_age_days` etc.), o teste `assert_fred_first_seen_before_available` continua como guarda do piso e o `warn_fred_first_seen_delays` (severity warn) mostra no log quantas observações foram atrasadas pelo nosso download.
  - Simulação (27/11/2026, snapshot de dev, `first_seen_audit_start` = 2026-11-16, ou seja, as observações de 16 a 24/11 vistas só no backfill de 26/11, de 2 a 9 dias depois): o modelo antigo dava `FAIL 42` no `assert_fred_first_seen_before_available` (build vermelho); o novo dá `PASS=170 WARN=1 (42)`, todos os testes de vazamento passam, 0 dias do gold usam um DGS2 com `available_date > D`, e as idades sobem (ex.: `dgs2_age_days` de 26/11: 3 → 13).
  - A rotina diária continua devendo rodar depois das divulgações dos EUA: com a regra do 2º dia útil sobra cerca de 1 dia útil de folga antes de o piso atrasar o dado.
  - **No CI** o `data/bronze/` não é persistido: o `fred_first_seen` varre só os JSON baixados no dia (pasta ausente = nada a varrer) e a tabela guarda o histórico (só inserção). Conferido com uma pasta só com o arquivo do dia: 1 observação nova inserida, a antiga intacta.
- **Disponibilidade das séries no gold**: a disponibilidade não é monótona, porque uma observação antiga pode sair depois de uma mais nova quando a vintage atrasa. Por isso o gold escolhe, para cada D, a **observação mais recente com `available_date ≤ D`** (range join, não as-of). Um retorno ou variação só é usado quando **todas** as observações que ele lê já saíram (`ret_*_available_date` no `int_series_long`). Caso contrário, fica NULL.

**Barra parcial do Yahoo**: o silver descarta só a barra cuja data é igual ou posterior ao dia corrente da bolsa no momento do build. O critério não usa `loaded_at`, porque o upsert do bronze não atualiza o `loaded_at` numa releitura idêntica. Uma regra "carregada antes do fechamento" poderia descartar para sempre uma barra válida (ex.: pregão encurtado nos EUA). Uma barra de dia passado que estava parcial na ingestão é corrigida pela execução incremental seguinte (lookback de 10 dias). No 1h vale o mesmo: o silver descarta a barra que ainda não terminou (`ts_utc + 1h > agora`).

- Quando várias observações ficam disponíveis no mesmo dia (uma semana inteira do H.10, ou sexta, sábado e domingo do DFF), o gold usa a **mais recente** (`int_series_long`).
- Os retornos e variações das séries não-PTAX são calculados sobre a **sequência de observações da própria série**, antes do join. Por exemplo, `ibov_ret_1d` de D é o retorno de D-2 para D-1, e `brent_ret_1d` é o retorno do BZ=F no último pregão antes de D.
- **Forward-fill limitado**: o valor do as-of só vale se `D - obs_date` for menor ou igual ao limite em dias corridos (vars do `dbt_project.yml`). Acima do limite, a feature fica NULL. As colunas `*_age_days`, `focus_age_days` e `ipca_days_since_release` mostram a idade do dado.

| série | limite (dias corridos) |
|---|---|
| Yahoo (incluindo ^VIX e ^TNX) e taxas BR | 10 |
| BZ=F (`max_age_brent`: há um buraco de 17 dias em abr/2009) | 21 |
| DFF e DGS2 (`max_age_daily_fred`: até 2006 o FRED atualizava o H.15 uma vez por semana) | 14 |
| DTWEXBGS e Focus | 21 |
| Meta Selic | 5 |
| IPCA | 45 desde a divulgação |

### Colunas do gold que mudaram de fonte na Fase 5.3

Nenhuma coluna mudou de nome, porque o ML, o `ml/suite.py` e o `enrichment/explain.py` usam esses nomes. Mudou a fonte:

| coluna | até a Fase 5.2 | desde a Fase 5.3 |
|---|---|---|
| `vix`, `vix_chg_5d`, `vix_age_days` | FRED VIXCLS (data do ALFRED) | Yahoo `^VIX`, D-1 |
| `brent_ret_1d`, `brent_ret_5d`, `brent_age_days` | FRED DCOILBRENTEU (spot da EIA, semanal, idade mediana 7) | Yahoo `BZ=F` (futuro ICE, 1º vencimento), D-1 |
| `dgs10`, `dgs10_age_days`, `us_slope_10y_2y` | FRED DGS10 | Yahoo `^TNX` (Cboe, juro de 10 anos em %), D-1 |
| `dff`, `dgs2`, `dtwexbgs*` (e os `diff_*`) | FRED, data do ALFRED ou regra | FRED, `max(regra, vintage estrita)`: idades ≥ 3 / ≥ 4 |

Conferência contra o FRED desde 2007:

| Yahoo × FRED | diferença média | outras medidas |
|---|---|---|
| ^VIX × VIXCLS | 0,001 ponto | corr 0,99999 |
| ^TNX × DGS10 | 0,011 p.p. | máx. 0,10 p.p. |
| BZ=F × spot da EIA | — | corr 0,995 nos níveis e 0,78 nos retornos diários do mesmo dia (futuro e spot não são a mesma coisa) |

Nas três séries, a correlação dos retornos com o FRED do dia seguinte ou do anterior fica perto de zero. Isso confirma que a data da barra do Yahoo é a data do pregão.

### Limitações conhecidas

- O FRED guarda só a última vintage (ver `ingestion/README.md`). É uma limitação aceita: o backtest pode sair um pouco otimista, principalmente no DTWEXBGS.
- **Yahoo não é fonte oficial**: o endpoint pode mudar, e o histórico pode ser corrigido sem aviso. Os filtros de barra ruim (O/H/L = 0, close fora de [low, high]) descartam 69 barras do BZ=F, quase todas de 2008 a 2011.
- **BZ=F é contrato contínuo de 1º vencimento**: na rolagem mensal, o retorno inclui a diferença entre vencimentos (salto de rolagem). Não há ajuste de rolagem.
- **BZ=F começa em 2007-07-30**: com ele, o `is_complete` fica em 41% em 2007 (146 dias sem Brent) e em 0% em 2006. Antes eram 97,6% em 2006 e 100% em 2007. De 2008 em diante continua 100%. Quem quiser 2006–2007 pode treinar sem `brent_*` (o `ml/suite.py` já tem a variante `sem_brent`).
- **DTWEXBGS**: a semana de 2021-03-08 a 2021-03-12 só foi publicada em 22/03/2021, uma semana depois do que a regra do H.10 assumia. A vintage atrasa a data nesse caso, e o `max` resolve. Antes de 2019-02 (início do ALFRED da série) vale só a regra, sem validação.
- **Regra de calendário × divulgação real antes do ALFRED**: DFF/DGS2 antes de 2005-06 e DTWEXBGS antes de 2019-02 ficam só na regra. Contra o ALFRED, a regra adiantaria a data em 10,8% das observações do DFF (as de fim de semana saem na terça) e em 2,8% das do DGS2. No período com ALFRED, o `max` corrige isso. Antes dele, é limitação aceita, e fica quase toda fora do `is_complete`.
- **`first_seen_at` só audita daqui para frente**: o histórico foi visto pela 1ª vez no backfill de 26/11/2026. Se a pasta `data/bronze/fred` não for preservada entre execuções do CI, a tabela continua (ela fica no DuckDB) e só os arquivos novos acrescentam observações. O Yahoo não tem auditoria equivalente: ali a regra D-1 depende só do horário de fechamento das bolsas.
- **DEXBZUS**: 39 semanas com feriado foram publicadas depois do que a regra prevê. Desde que a série entrou no `fred_first_release` (ALFRED a partir de 2014), a vintage estrita atrasa a data em 62 observações (27/11/2026). A série não entra no gold.
- **IPCA**: a regra do dia 15 de M+1 é conservadora, mas não foi validada contra o calendário oficial de divulgação do IBGE.
- **`bronze.fred_first_release` / `bronze.fred_first_seen` ausentes** (bronze novo, fixture de teste): o build continua rodando, com todas as observações na regra (macros `first_release_select` / `first_seen_select`). No target `prod`, o teste `assert_first_release_tables_exist_in_prod` reprova se alguma das duas faltar.

## `gold.features_daily`

- **Linhas**: todos os dias úteis não projetados do calendário, de 1994-07-01 até a última PTAX. O teste `assert_gold_matches_calendar` garante que não sobra nem falta dia.
- **Câmbio (D)**: `fx_ret_1d/5d/21d` (log), `fx_vol_21d` (desvio padrão de 21 retornos diários × √252), `fx_dist_ma21/63` (log do preço sobre a média móvel), `fx_spread` e `fx_spread_bps`. A PTAX de 1994-07-01 (paridade administrada) não é usada como preço: os retornos que passam por ela ficam NULL.
- **Juros**: `selic_target`, `selic_eff_aa`, `cdi_aa`, `dff`, `dgs2`, `dgs10` (^TNX), `us_slope_10y_2y`, `diff_selic_dff`, `diff_cdi_dff`, `diff_selic_dgs2` e `real_rate_exante` (meta Selic menos o IPCA Focus do ano).
- **Globais**: `dtwexbgs` e `dtwexbgs_ret_5obs` (com `dtwexbgs_obs_date`/`dtwexbgs_available_date`), `dxy_ice_ret_1d/5d`, `vix` e `vix_chg_5d` (^VIX), `brent_ret_1d/5d` (BZ=F), `ibov_ret_1d/5d`, `ewz_ret_1d/5d`.
- **Focus** (calc_base 0, mediana): `focus_fx_eoy_median` (câmbio no fim do ano de D) e `focus_fx_eoy_gap` = log(Focus/PTAX); `focus_fx_month_median` (mês de referência mais próximo, ≥ mês de D) e `focus_fx_month_gap` = log(Focus do mês/PTAX), pedido do ML: o nível fica fora das features (`focus_fx_*_median` no `ml/config.py`), o gap entra; `focus_selic_eoy_median` e `focus_ipca_eoy_median`. A referência é sempre escolhida **dentro do boletim mais recente disponível**, sem misturar boletins. Depois do último Copom do ano, o Focus deixa de trazer a Selic do ano corrente (ela já é conhecida). Nesse caso usamos a meta vigente e marcamos `focus_selic_eoy_is_fallback = true` (5,5% das linhas desde 2007, sempre no fim de novembro ou em dezembro).
- **IPCA**: `ipca_mom_pct` e `ipca_12m_pct` do último mês divulgado até D, com `ipca_ref_month` e `ipca_available_date`.
- **`is_complete`**: verdadeiro quando todas as features principais estão preenchidas (os alvos não entram nessa conta). Na prática, a partir de 2008 (o BZ=F começa em 2007-07-30; ver Limitações). O ML deve filtrar por ele.
- **Alvos** (as únicas colunas que olham para frente): `target_ret_1d` = log(PTAX[D+1]/PTAX[D]), `target_ret_5d` = log(PTAX[D+5]/PTAX[D]) nos dias úteis do calendário, `target_up_1d/5d` = retorno > 0, e `target_date_1d/5d`. Ficam NULL enquanto o futuro não existe. O ML **não pode** usar nenhuma coluna `target_*` como feature.

### Onde entram as notícias (Fases 4 e 6)

Hoje o gold não depende de notícias. Quando existir `bronze.news` classificado, o caminho é este:

1. Criar `silver.news_daily`: converter `published_at_utc` para BRT, atribuir cada notícia ao primeiro dia útil D cujo corte (13h BRT de D, a âncora da PTAX) seja posterior à publicação, e agregar por D (contagem, sentimento médio, tópicos). Essa D é a `available_date`.
2. Em `features_daily.sql`, há um placeholder (`-- news: placeholder for Phase 4/6`) no lugar do CTE. Basta fazer um join `available_date = date` (ou um as-of com limite de idade) e acrescentar as colunas ao contrato em `_gold.yml`. O teste de correlação com o alvo (`assert_no_feature_correlates_with_target`) passa a cobrir as colunas novas sozinho.
3. Decidir se as features de notícias entram no `is_complete`. Como o histórico de notícias é curto (o backfill começa em 2024), a recomendação é **não** incluir e deixar o ML tratar os NULLs.

## Testes

- **Genéricos**: `unique`/`not_null` nas chaves, `unique_combination` nas chaves compostas, `accepted_values` e `accepted_range` (próprio) em preços, taxas, retornos e idades.
- **Freshness** das sources pelo `loaded_at` (UTC): avisa com 3 dias e dá erro com 7; no Focus, 8 e 15. Roda com `dbt source freshness`, que não faz parte do `dbt build`.
- **Singulares** (`tests/`):
  - `assert_no_leakage_focus`: o boletim usado em D tem `available_date <= D`, e a regra é reconferida de forma independente (a segunda-feira seguinte à `Data` precisa ser ≤ D).
  - `assert_no_leakage_ipca`: o IPCA usado foi divulgado até D (dia 15 de M+1 ≤ D) e não havia um mês mais novo já disponível.
  - `assert_no_leakage_dtwexbgs`: a segunda-feira da semana da observação + 8 dias ≤ D (a divulgação é na segunda às 16h15 ET; o primeiro uso, na terça).
  - `assert_no_leakage_market_lag`: para DFF, DGS2 e DTWEXBGS, a observação usada em D tem a 1ª vintage (`bronze.fred_first_release`) **antes de D**. Para os tickers do Yahoo (incluindo ^VIX, BZ=F e ^TNX), a observação é uma barra limpa do bronze, datada antes de D. Idades mínimas: Yahoo e taxas BR ≥ 1, DFF/DGS2 ≥ 3, DTWEXBGS ≥ 4, Focus ≥ 3.
  - `assert_no_leakage_brent` (refeito na 5.3): a barra do BZ=F usada em D é limpa no bronze, é anterior a D e é a mais recente entre as anteriores a D.
  - `assert_no_leakage_return_inputs`: todas as observações lidas por um retorno ou variação (1 ou 5 para trás) já estavam disponíveis em D.
  - `assert_fred_release_dates_consistent` (do revisor, adaptado nas Fases 5.2 e 5.3): recalcula **exatamente** a regra de calendário a partir do bronze (2º dia útil EUA, quarta da EIA, segunda/terça do H.10). Confere `rule_release_date`, `release_date = max(regra, vintage estrita)`, `release_source` e `available_date`. Nenhuma `release_date` pode ficar antes da regra.
  - `assert_fred_first_seen_before_available` (5.3): a auditoria contra o 1º download da nossa ingestão, descrita acima.
  - `assert_first_release_tables_exist_in_prod` (5.3): no target `prod`, reprova se `bronze.fred_first_release` ou `bronze.fred_first_seen` não existirem.
  - Acrescentados pelo revisor: `assert_no_leakage_fx_windows` (features da PTAX recalculadas sem window functions), `assert_no_leakage_series_returns` (retornos das séries não-PTAX recalculados a partir do silver) e `assert_no_leakage_rate_levels` (níveis de juros recalculados como "última observação com `available_date <= D`").
  - `assert_targets_match_calendar`: os alvos são recalculados a partir de `silver.bcb_ptax` e do `business_day_seq` (join, sem window function) e precisam bater.
  - `assert_no_feature_correlates_with_target`: nenhuma coluna numérica que não seja alvo tem |corr| > 0,9 com os alvos. As colunas são descobertas na relação.
  - `assert_gold_matches_calendar`, `assert_holiday_seed_matches_ptax_history`, `assert_calendar_covers_future` e `assert_selic_target_no_future_dates`.
- Teste de mutação (nov/2026): juntar pela data da observação em vez da disponibilidade gera 5.202 violações no DTWEXBGS e 8.104 no IPCA (contagem por dia do gold). No Focus, o revisor obteve 26.099 violações no teste singular (somando os 4 conjuntos) e 6.731 no `focus_age_days`. Ou seja, os testes pegam o vazamento clássico.
- Checagem contra o ALFRED (27/11/2026, Fase 5.3): desde 2012, **0** dias do gold (3.732 por série) usam DFF, DGS2 ou DTWEXBGS antes da 1ª vintage do ALFRED, contando inclusive as vintages anômalas (mesmo dia ou antes da observação). Nenhuma `release_date` do `silver.fred` fica antes da regra de calendário. Para VIX, Brent e juro de 10 anos, que agora vêm do Yahoo, a data do ALFRED é a hora em que o **FRED** republicou o número, e não a hora em que o mercado o tornou público. O fechamento do pregão de D-1 é usado antes dessa republicação (por exemplo, em 681 dias no VIX) por desenho, não por vazamento. Contra o Yahoo, 0 dias usam uma barra que não seja anterior a D, e 0 dias ignoram uma barra mais nova já fechada.
- Mutações da Fase 5.3, todas reprovadas pelos testes:

| mutação | resultado |
|---|---|
| regra 1 dia útil EUA mais cedo | 66.173 falhas em `assert_fred_release_dates_consistent` |
| vintage volta a valer sozinha, como na 5.2 | 13.237 falhas |
| VIX usável no próprio dia do pregão | 15.845 falhas em `market_lag` e ~7.900 em `series_returns`, `return_inputs` e `rate_levels` |
| auditoria `first_seen` a partir de 2026-10-01, pegando as linhas do backfill | 276 falhas |
| target `prod` sem `bronze.fred_first_release` | 1 falha (no `dev`, passa) |

- Histórico: antes da Fase 5.2, com a regra fixa de D-2, havia 209 dias com vazamento no DGS10, ~203 no DGS2, 817 no DFF e 15 no VIX (números do revisor). No Brent, antes da Fase 5.1, eram 2.975 de 2.977.
