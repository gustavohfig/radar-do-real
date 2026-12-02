# ingestion/

Coleta das fontes para a camada **bronze**: JSON bruto e imutável em `data/bronze/` e uma tabela no schema `bronze` do DuckDB (`data/radar.duckdb`).

| Módulo | Fonte | Tabela |
|---|---|---|
| `common.py` | helpers: paths, logging, HTTP com retry/backoff, escrita imutável, conexão DuckDB | — |
| `bcb_sgs.py` | BCB SGS (qualquer código de série) | `bronze.bcb_sgs` |

## Como rodar

```bash
# carga histórica completa (tabela vazia = desde 1980-01-01; janelas sem dado são vazias)
.venv/Scripts/python.exe -m ingestion.bcb_sgs --series 1 10813

# incremental (padrão): última data carregada da série - 7 dias, até hoje (BRT)
.venv/Scripts/python.exe -m ingestion.bcb_sgs --series 1 10813

# backfill/reprocesso de um período específico
.venv/Scripts/python.exe -m ingestion.bcb_sgs --series 1 --start 2020-01-01 --end 2020-12-31
```

Opções: `--lookback-days N` (margem do incremental, padrão 7), `--db caminho`, `--log-level DEBUG`.

## BCB SGS: o que foi verificado na API (nov/2026)

Endpoint (sem chave): `GET https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados?formato=json&dataInicial=dd/mm/aaaa&dataFinal=dd/mm/aaaa`

- **Janela máxima de 10 anos** por requisição em séries diárias. `01/01/2016–01/01/2026` funciona; `01/01/2016–02/01/2026` devolve **HTTP 406** com `{"error": "O sistema aceita uma janela de consulta de, no máximo, 10 anos..."}`. Sem `dataInicial` também dá 406. O módulo fatia em `[início, início + 10 anos - 1 dia]`.
- **Formato**: `[{"data": "26/11/2026", "valor": "5.7446"}, ...]`. A data vem em `dd/mm/aaaa` e o valor é **string** com ponto decimal (4 casas). Guardamos `value_raw` (string original) e `value` (DOUBLE).
- **Feriados e fins de semana não aparecem** (só dias com PTAX). Ex.: 20/11/2026 (Consciência Negra, feriado nacional desde 2024) e o fim de semana 21–22/11 não existem. O calendário de dias úteis e o forward-fill ficam para o silver (dbt).
- **Janela sem observação** (ex.: só um fim de semana) devolve **HTTP 404** `{"erro": {"statusCode": 404, "detail": "...Value(s) not found"}}`. O módulo trata como lista vazia.
- **Data mal formatada** (ex.: `2026-01-01`) devolve **HTTP 400** `{"erro": "dataInicial invalida..."}`. Não há retry (erro do cliente).
- **WAF/rate limit**: rajadas de requisições (umas 20 em cerca de 1 minuto, durante a investigação) fazem o BCB bloquear o IP por alguns minutos (observado: cerca de 6 min). O bloqueio vem como **HTTP 200 com `text/html`** ("Requisição inválida! ... código de erro ..."), não como 429. Respostas em cache na CDN (`cache-control: public, max-age=900`) continuam saindo durante o bloqueio, o que engana um teste com URL repetida. Por isso:
  - o retry também considera "200 sem JSON" como falha temporária (backoff exponencial com jitter, 6 tentativas, até 5 min de espera). Um 200 com `application/json` mas corpo inválido ou truncado (conexão cortada no meio) entra na mesma regra, porque é transitório e a releitura resolve;
  - já um **404 que não é JSON** (página HTML de erro da CDN/roteamento) falha na hora com `HttpError`, sem retry. O 404 "legítimo" da API (janela vazia) sempre vem em JSON; um 404 em HTML indica URL/rota errada, que é determinística, e repetir só gastaria uns 5 min de backoff (no CI inclusive) para falhar igual. O bloqueio do WAF observado vem como 200, não como 404;
  - há pausa de 3 s entre janelas;
  - cada janela é commitada separadamente, então um backfill interrompido continua de onde parou na próxima execução incremental.
- **Série 1 começa em 28/11/1984.** Antes de 01/07/1994 os valores estão nas moedas antigas (Cruzeiro, Cruzado, Cruzado Novo, Cruzeiro Real), por isso vão de milhares a centavos. Ex.: 2828.0000 em 1984 e 11.3580 no fim de 1989. **O silver deve cortar em `date >= 1994-07-01` (Plano Real)** ou converter. O bronze guarda tudo como veio.
- Séries de interesse:
  - `1`: dólar comercial **venda**, PTAX (R$/US$), diária. É o alvo do modelo.
  - `10813`: dólar comercial **compra** (R$/US$), diária. Também começa em 28/11/1984 e tem exatamente as mesmas datas da série 1 (10.523 cada). Após o Real, o spread médio venda-compra é 0,00076 sem o outlier de 01/07/1994 (0,00078 com ele) e a venda nunca fica abaixo da compra. Serve para o spread e para checar consistência.
- **Datas atípicas** (a tratar no silver, o bronze não mexe):
  - **31/12**: das 29 ocorrências na série 1, **23** repetem exatamente o valor do dia útil anterior (ex.: 30/12/2025 e 31/12/2025 = 5.5024). A partir de 1996 são 21 de 22 (só 1998 difere); as outras exceções são todas pré-Real (1986, 1987, 1991, 1992, 1993). É um dia sem PTAX nova e não deve virar retorno zero no modelo.
  - **1994-07-01 (primeiro dia do Real)**: venda 1.0000 e compra 0.9000, spread de 0,10. Sem ele, a média pós-Real do spread é 0,00076 (com ele, 0,00078), e o maior spread restante é 0,0051, em 18/05/2017. É um valor de abertura/paridade administrada, não um preço de mercado. O silver deve tratá-lo (excluir do spread/das features ou marcar com flag) em vez de deixá-lo distorcer estatísticas. Os dias seguintes já voltam ao normal (0.9400/0.9350 em 04/07).
  - **1989-01-15 (domingo)**: único registro em fim de semana (época do Plano Verão). Fica antes do corte de 1994.
  - Pós-Real, o maior intervalo entre observações é de 5 dias corridos (feriados emendados).
- Revisões: o BCB raramente revisa a PTAX, mas a carga incremental relê os últimos 7 dias e, se `value_raw` mudar, atualiza a linha (`loaded_at` passa a ser a data da mudança). Linhas removidas na fonte **não** são apagadas no bronze. `source_file` aponta para o arquivo que inseriu ou alterou a linha por último. Uma releitura sem mudança não troca o `source_file`.

## Contrato `bronze.bcb_sgs`

Grão: uma linha por série por data de observação. Chave: `(series_code, date)` (PRIMARY KEY).

| coluna | tipo | descrição |
|---|---|---|
| `series_code` | INTEGER | código SGS |
| `date` | DATE | data da observação (dia útil BR) |
| `value` | DOUBLE | valor numérico |
| `value_raw` | VARCHAR | valor como veio da API |
| `source_file` | VARCHAR | arquivo bronze de onde a linha veio (relativo à raiz do projeto) |
| `loaded_at` | TIMESTAMP (UTC) | última vez que a linha foi inserida ou teve o valor alterado |

Idempotência: `INSERT ... ON CONFLICT (series_code, date) DO UPDATE ... WHERE value_raw <> EXCLUDED.value_raw`. Rodar duas vezes não duplica nem altera linhas iguais.

## Arquivos bronze

`data/bronze/bcb_sgs/serie=<codigo>/<ingested_at_utc>_<inicio>_<fim>.json`, um por requisição, nunca sobrescrito. O conteúdo é `{"metadata": {...}, "response": <corpo original>}`, e `metadata` traz source, series_code, ingested_at_utc, url, http_status, window_start/end e record_count. A gravação é atômica (`.tmp` e depois rename) e falha se o arquivo já existir.

**Linhagem oficial = `source_file`.** O JSON é gravado *antes* da transação no DuckDB. Se o parse ou o commit falharem depois disso, o arquivo fica no disco sem nenhuma linha apontando para ele (JSON "órfão"). Também ficam sem referência os arquivos de releituras incrementais que não mudaram nada (o `source_file` só troca quando `value_raw` muda) e os de janelas vazias (404). Ou seja, a pasta pode ter mais arquivos do que o banco referencia (em 26/11/2026, depois do backfill e de três incrementais: 16 arquivos e 10 `source_file` distintos; um deles é o órfão de uma execução cujas linhas não chegaram a ser commitadas (o backfill seguinte da mesma janela é que aparece como `source_file`), `serie=1/20261127T011220593304Z_19800101_19891231.json`). Isso é esperado: o bronze guarda tudo o que foi recebido, e quem quiser saber de onde veio cada linha deve usar `bronze.bcb_sgs.source_file`, não listar a pasta. Reprocessar a partir dos arquivos deve ser idempotente pelo mesmo upsert.

## Métricas do CLI

Por série: `fetched` = registros crus devolvidos pela API (soma das janelas); `duplicates` = registros descartados no dedupe por `(series_code, date)` dentro da janela; `inserted`/`updated`/`unchanged` = resultado do upsert. Sempre vale `fetched = duplicates + inserted + updated + unchanged`.

## Erros de parse

Um registro inválido (data ruim, `valor` ausente/vazio/com vírgula, ou não finito como `NaN`/`inf`) derruba a janela inteira com o mesmo tipo de exceção (`ValueError`, `KeyError` ou `TypeError`), e a mensagem traz o código da série, a janela e o registro problemático. Nada da janela é gravado no DuckDB (o JSON bruto fica, ver acima).

---

## Fase 3: demais fontes macro e de mercado (nov/2026)

| Módulo | Fonte | Tabela(s) |
|---|---|---|
| `bcb_sgs.py` (upsert agora via `bronze_upsert`) | BCB SGS, novas séries 432, 11, 1178, 12, 433, 13621 | `bronze.bcb_sgs` |
| `bcb_focus.py` | BCB Focus, expectativas de mercado (API Olinda/OData) | `bronze.bcb_focus` |
| `fred.py` | FRED (St. Louis Fed) | `bronze.fred` |
| `yahoo.py` | Yahoo Finance via `yfinance` | `bronze.yahoo` (diário), `bronze.yahoo_intraday` (1h) |
| `bronze_upsert.py` | upsert genérico idempotente (chave natural + coluna de payload bruto para detectar mudança) | — |
| `run_all.py` | roda todas as fontes em sequência (para o GitHub Actions) | — |

```bash
.venv/Scripts/python.exe -m ingestion.run_all                 # tudo, incremental (tabela vazia = histórico completo)
.venv/Scripts/python.exe -m ingestion.run_all --only fred yahoo
.venv/Scripts/python.exe -m ingestion.bcb_sgs --series 432    # uma série SGS (uma por vez, por causa do WAF)
.venv/Scripts/python.exe -m ingestion.bcb_focus [--dataset annual_cambio ...] [--full]
.venv/Scripts/python.exe -m ingestion.fred [--series DGS10 DFF] [--start 2020-01-01]
.venv/Scripts/python.exe -m ingestion.yahoo [--tickers EWZ] [--skip-intraday] [--full]
```

O `run_all` não para na primeira falha: registra o erro, segue para a próxima fonte e sai com código 1 se alguma falhou. Dentro do SGS a falha também é isolada **por série**: uma série com erro é logada e as seguintes continuam; no fim, a fonte `bcb_sgs` fica marcada como falha. Entre séries SGS há uma pausa de 20 s (120 s logo depois de uma série que falhou, porque a causa provável é o bloqueio do WAF do BCB), além dos 3 s entre janelas do próprio `bcb_sgs`.

**Datas "de hoje"** (fim padrão do intervalo pedido e, portanto, o `<fim>` no nome dos arquivos bronze) usam o calendário de `America/Sao_Paulo` em todas as fontes (`common.today_br()`). O carimbo `<ts>` no início do nome e o `loaded_at` continuam em UTC (são instantes, com sufixo `Z`).

**Chave duplicada no frame**: `bronze_upsert.upsert_frame` recusa um frame com chave natural repetida (`DuplicateKeyError`, que é `ValueError` e `duckdb.IntegrityError`) antes de qualquer escrita. Os módulos já deduplicam (última ocorrência vence) antes de chamar o upsert; o erro só aparece se essa etapa for esquecida. Se o `ROLLBACK` falhar, a falha é logada e a exceção original é que sobe. Se o erro vier do próprio `COMMIT`, o DuckDB já encerrou a transação: o `ROLLBACK` seguinte ("no transaction is active") é esperado e vai só para o log em DEBUG.

As fontes novas seguem o contrato do SGS: o JSON bruto vai para `data/bronze/<fonte>/...` (imutável, `{"metadata", "response"}`, gravado antes da transação), cada página ou requisição é commitada separadamente, o upsert só altera uma linha quando o payload bruto muda, e `source_file`/`loaded_at` têm a mesma semântica. As métricas do CLI obedecem `fetched = duplicates + inserted + updated + unchanged`.

### BCB SGS: séries novas

Códigos conferidos na API (`/dados/ultimos/N`):

| código | série | calendário | observações |
|---|---|---|---|
| 432 | Meta Selic (% a.a.) | **dias corridos**, inclusive fins de semana | Começa em 05/03/1999. **A API já traz datas futuras até a próxima reunião do Copom** (em 26/11/2026 ia até 09/12/2026). Com `--end` = hoje (o padrão) elas não entram. O silver não deve usar data > D. |
| 11 | Selic efetiva diária (% a.d.) | dias úteis | Começa em 04/06/1986. **Vale 0,0 em 14–16/03/1990** (feriado bancário do Plano Collor). Antes do Real chega a 3,6% ao dia. |
| 1178 | Selic efetiva anualizada, base 252 (% a.a.) | dias úteis | Mesma grade da 11. Antes do Real chega a 790.799% a.a.; depois, o máximo é 173,23. É a melhor série para o diferencial de juros contra o DFF. |
| 12 | CDI diário (% a.d.) | dias úteis | Começa em 06/03/1986. Costuma vir com um dia útil de defasagem em relação à 11. |
| 433 | IPCA, variação mensal (%) | mensal, datado no dia 1 do mês de referência | Começa em 01/1980 (pico de 82,39%). **O IBGE divulga por volta do dia 10 do mês seguinte**: o valor datado 01/10/2026 só existe a partir de ~10/11/2026. O gold precisa defasar pela data de divulgação, senão vaza futuro. |
| 13621 | Reservas internacionais, total (US$ milhões) | dias úteis | Começa em 01/09/1998. O dado é do dia útil anterior (D-1). |

A ordem do endpoint `/ultimos/N` não é garantida (a 1178 veio decrescente). O `bcb_sgs` não usa esse endpoint.

### BCB Focus (Olinda)

Endpoint: `https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/<EntitySet>?$filter=...&$orderby=...&$top=...&$skip=...&$format=json` (sem chave). O serviço tem 13 entity sets (ver `$metadata`).

O que verificamos:
- **O espaço precisa ir como `%20`.** O `requests` codifica espaço como `+`, e com isso o Olinda responde **HTTP 400** `"The types 'Edm.Boolean' and 'Edm.String' are not compatible."`. Por isso o módulo monta a query string com `urllib.parse.quote`. O erro vem como texto `/*{ "codigo": 400, ... }*/`, que não é JSON válido.
- `$count=true` responde **HTTP 500 "Erro desconhecido"**, então não usamos.
- Não encontramos limite de página no servidor: sem `$top`, veio o conjunto inteiro (147 mil registros, 5,6 MB, em 6 s). Mesmo assim paginamos com `$top=10000`/`$skip` e um `$orderby` determinístico (`Data,DataReferencia|Reuniao,baseCalculo`). Na carga histórica, a soma das páginas bateu exatamente com o total sem paginação (39.635 registros em Câmbio anual), então não houve buraco nem repetição. Se o BCB publicar dados no meio de uma paginação, alguma linha pode escapar, mas o lookback de 14 dias da execução seguinte relê o trecho.
- **`Data` é a data a que a estatística se refere, não a data de publicação.** Em 26/11/2026, o último `Data` era 19/11/2026: o Focus sai às segundas com dados até a sexta anterior, e 20/11 foi feriado. Na prática, o dado de D só fica disponível alguns dias depois de D. **O gold deve aplicar uma defasagem de disponibilidade** (ex.: só usar `Data <= segunda-feira de publicação - 3 dias`) em vez de `Data <= D`. Daqui para frente, o `loaded_at` da primeira inserção registra a disponibilidade observada.
- Dias sem pesquisa (feriados e fins de semana) não aparecem (ex.: 02/11/2026).
- `baseCalculo`: 0 = respostas dos últimos 30 dias; 1 = apenas as atualizadas nos últimos 5 dias úteis. Guardamos as duas.
- No histórico antigo, `numeroRespondentes`, `Minimo` e `Maximo` vêm nulos, por isso as colunas são anuláveis. A mediana nunca é nula nos conjuntos carregados.
- `IndicadorDetalhe` vem `null` nos indicadores carregados e vira `''` para poder compor a PRIMARY KEY.
- Revisões: não observamos nenhuma. O upsert compara o `record_raw` (JSON canônico do registro): se o BCB recalcular algo, a linha é atualizada.

**Conjuntos escolhidos** (`--dataset`):

| nome | entity set | indicador | por quê |
|---|---|---|---|
| `annual_cambio` | `ExpectativasMercadoAnuais` | Câmbio | Expectativa de câmbio para o fim do ano (a manchete do Focus), até 5 anos à frente. |
| `annual_selic` | `ExpectativasMercadoAnuais` | Selic | Juros esperados para o fim de cada ano. |
| `annual_ipca` | `ExpectativasMercadoAnuais` | IPCA | Inflação esperada (credibilidade e juro real). |
| `monthly_cambio` | `ExpectativaMercadoMensais` | Câmbio | Expectativa para o fim de cada mês, no formato `MM/AAAA`. É o horizonte mais curto disponível e o mais próximo do alvo de 1 a 5 dias. |
| `selic_meeting` | `ExpectativasMercadoSelic` | Selic | Trajetória esperada por reunião do Copom (`R8/2026`). Capta surpresas de política monetária melhor do que a anual. |

Ficaram de fora as variantes **Top5** (amostra de 5 instituições, redundante e com menos histórico) e as de inflação 12/24 meses. Para incluí-las, basta acrescentar uma entrada em `DATASETS`.

#### Contrato `bronze.bcb_focus`

Grão: uma estatística por (entity set, indicador, detalhe, data, referência, base de cálculo). PK: `(endpoint, indicator, indicator_detail, date, reference, calc_base)`.

| coluna | tipo | descrição |
|---|---|---|
| `endpoint` | VARCHAR | entity set do OData |
| `indicator` | VARCHAR | `Indicador` (ex.: `Câmbio`) |
| `indicator_detail` | VARCHAR | `IndicadorDetalhe`, `''` quando nulo |
| `date` | DATE | `Data` |
| `reference` | VARCHAR | `DataReferencia` (`2026`, `11/2026`) ou `Reuniao` (`R8/2026`) |
| `calc_base` | INTEGER | `baseCalculo` (0 = 30 dias, 1 = 5 dias úteis) |
| `mean`, `median`, `std_dev`, `min`, `max` | DOUBLE | estatísticas (podem ser nulas no histórico antigo) |
| `respondents` | INTEGER | `numeroRespondentes` (nulo no histórico antigo) |
| `record_raw` | VARCHAR | JSON canônico do registro (detecção de mudança) |
| `source_file`, `loaded_at` | VARCHAR, TIMESTAMP | linhagem, como no SGS |

Bronze: `data/bronze/bcb_focus/dataset=<nome>/<ts>_since<AAAAMMDD|full>_skip<NNNNNNN>.json`, um arquivo por página. Incremental: maior `Data` carregada do conjunto − 14 dias (`$filter=... and Data ge 'AAAA-MM-DD'`). A carga histórica gera cerca de 104 MB de JSON (o `indent=1` do `common.write_immutable_json` pesa); as execuções diárias geram poucos KB.

O `metadata.url` gravado passa pelo `redact_url`, que re-codifica a query com `+`. Essa URL serve só como registro: para repetir a chamada no Olinda, é preciso trocar `+` por `%20`.

### FRED

Endpoint: `GET https://api.stlouisfed.org/fred/series/observations?series_id=..&api_key=..&file_type=json&observation_start=..&observation_end=..`.

- **A chave é obrigatória** (`FRED_API_KEY`, lida do `.env` ou do ambiente) e nunca é logada nem gravada. A URL guardada no metadata passa pelo `redact_url` (`api_key=***`), o corpo JSON do FRED não devolve a chave e o `get_with_retry` só loga a classe das exceções de rede. Conferido: nenhum arquivo em `data/bronze/` contém a chave.
- Os erros vêm em JSON com HTTP 400: série inexistente (`"The series does not exist."`) ou chave inválida (`"api_key is not registered"`). Os dois falham na hora, sem retry.
- Limite de 120 requisições por minuto. Cada requisição devolve até 100.000 observações (`limit` padrão), em ordem crescente. A maior série, DFF (desde 1954, em dias corridos), tem 26.445, então basta **uma requisição por série, sem paginação**. Se algum dia vier `count > len(observations)`, o módulo falha em vez de truncar.
- **O valor `"."` indica observação ausente** (feriado nos EUA ou dia sem cotação). **A linha é mantida**, com `value = NULL` e `value_raw = '.'`. Assim o silver vê o buraco explicitamente e decide entre forward-fill e descarte, em vez de confundi-lo com uma data que não veio.
- Vintages: cada observação traz `realtime_start`/`realtime_end` (ALFRED). Pedimos sempre a vintage corrente e guardamos o `realtime_start`. Quando o FRED revisa um valor, o `value_raw` muda e o upsert atualiza a linha. Ou seja, o bronze guarda a última vintage, não o histórico de vintages.
- Defasagem: DTWEXBGS e DEXBZUS saem uma vez por semana (release H.10, às segundas, com dados até a sexta anterior). As demais saem com D-1. Por isso o lookback padrão é de 30 dias.

> **RISCO DE VAZAMENTO para o gold (FRED)**
>
> 1. **Defasagem semanal (DEXBZUS, DTWEXBGS).** O valor datado de uma terça, por exemplo, só existe publicamente na segunda seguinte (H.10). A coluna `date` é a data de *referência*, não a de *disponibilidade*. Se o gold juntar por `date`, a feature de D usa um número que só foi publicado em D+3 a D+7. O gold precisa calcular uma data de disponibilidade (no mínimo, a próxima publicação do H.10 depois de `date`; no conservador, `date` + 7 dias corridos levado ao dia útil seguinte) e juntar por ela, com forward-fill a partir daí. As séries D-1 (DGS10, DGS2, DFF, VIXCLS, DCOILBRENTEU) também devem entrar no gold com pelo menos 1 dia útil de defasagem.
> 2. **Só a última vintage.** O bronze guarda o valor revisado mais recente (`realtime_start` da vintage corrente); quando o FRED revisa, a linha é sobrescrita. Um backtest sobre essas linhas usa valores que não existiam na data do sinal. Para as séries de mercado (taxas, VIX, Brent, câmbio) as revisões são raras e pequenas; para índices compilados (DTWEXBGS) podem ser maiores. **Limitação aceita e documentada**: a métrica de backtest pode sair otimista. Alternativa futura (não implementada): pedir as vintages pelo ALFRED (`realtime_start`/`realtime_end` ou `vintage_dates` no mesmo endpoint) e guardar o histórico de vintages com chave `(series_id, date, realtime_start)`, para o gold usar o valor "como era conhecido" em cada D.

| series_id | série | começa | obs. |
|---|---|---|---|
| `DTWEXBGS` | Dólar amplo nominal (jan/2006 = 100) | 2006-01-02 | semanal (H.10) |
| `DGS10` | Treasury 10 anos (%) | 1962-01-02 | |
| `DGS2` | Treasury 2 anos (%) | 1976-06-01 | extra: inclinação da curva e front-end |
| `DFF` | Fed Funds efetivo (%) | 1954-07-01 | **dias corridos** (inclui fins de semana), nenhum `"."` |
| `VIXCLS` | VIX | 1990-01-02 | |
| `DCOILBRENTEU` | Brent spot (US$/barril) | 1987-05-20 | tem mais `"."` (1.173), por causa dos feriados europeus |
| `DEXBZUS` | BRL por USD, noon buying rate de NY | 1995-01-02 | extra: segunda fonte para o câmbio, com diferença média de 0,21% contra a PTAX |

#### Contrato `bronze.fred`

PK `(series_id, date)`. Colunas: `series_id` VARCHAR, `date` DATE, `value` DOUBLE (NULL quando `"."`), `value_raw` VARCHAR, `realtime_start` DATE, `source_file`, `loaded_at`. Bronze: `data/bronze/fred/series=<id>/<ts>_<inicio>_<fim>.json`.

### FRED: 1ª divulgação (`ingestion/fred_first_release.py`, Fase 5.2)

ALFRED, endpoint `fred/series/observations` com `output_type=4` (só a 1ª vintage de cada observação): o `realtime_start` devolvido é a data em que o valor apareceu no FRED pela 1ª vez.

- **Séries**: DCOILBRENTEU, DGS10, DGS2, DFF, VIXCLS, DTWEXBGS e DEXBZUS (`SERIES`; o DEXBZUS entrou depois da Fase 8: não vai para o gold, mas o `silver.fred` passa a corrigir as semanas publicadas depois da regra do H.10).
- **Janelas anuais** de observação (o ALFRED devolve HTTP 400 quando o período de tempo real tem vintages demais), começando no ano da 1ª vintage da série (endpoint `vintagedates`). Incremental: última observação carregada − 30 dias (`--lookback-days`); `--full` refaz desde a 1ª vintage.
- **Só inserção** (`INSERT ... ON CONFLICT DO NOTHING`, PK `(series_id, obs_date)`): a 1ª divulgação nunca muda, então uma releitura não sobrescreve nada. Cada janela é gravada numa transação.
- **Falha isolada por série** (Fase 5.3): se uma série falha, o erro é logado e as demais continuam; no fim o `run()` levanta `SeriesFailed` e o CLI sai com código 1. As janelas já gravadas da série que falhou ficam.
- A chave nunca aparece: a URL do metadata passa pelo `redact_url`.
- Tabela `bronze.fred_first_release`: `series_id`, `obs_date`, `first_release_date`, `value`, `value_raw`, `source_file`, `loaded_at`. Bronze JSON em `data/bronze/fred_first_release/series=<id>/`.
- **Não é hora de publicação.** O `realtime_start` do ALFRED tem casos impossíveis (VIX no mesmo dia em 3.081 observações e no dia útil anterior em feriados dos EUA; Brent e DGS/DFF com vintage antes da observação; e o corte no início da janela pedida). Por isso o silver só usa essa data para **atrasar** a regra de calendário, nunca para adiantar (ver `dbt/README.md`).

```bash
.venv/Scripts/python.exe -m ingestion.fred_first_release                 # incremental, todas as séries
.venv/Scripts/python.exe -m ingestion.fred_first_release --series DFF --full
```

### FRED: 1º download (`ingestion/fred_first_seen.py`, Fase 5.3)

Auditoria independente das datas do ALFRED. Varre os JSON de `data/bronze/fred/series=*/` e grava, para cada observação com valor (`"."` não conta), a hora do **1º arquivo** que a trouxe (`metadata.ingested_at_utc`, UTC).

- Tabela `bronze.fred_first_seen`: `series_id`, `obs_date`, `first_seen_at` (TIMESTAMP UTC), `source_file`; PK `(series_id, obs_date)`, **só inserção**: um arquivo posterior nunca move a data para frente.
- `first_seen_at` é um limite superior da publicação: se baixamos o valor em t, ele era público em t. Só vale para o que foi baixado logo depois de sair; o histórico inteiro foi visto pela 1ª vez no backfill de 26/11/2026 e só fica registrado. O teste dbt `assert_fred_first_seen_before_available` audita as observações a partir de 2026-11-28.
- Varre a pasta inteira a cada execução (dezenas de arquivos, poucos segundos) e é idempotente. Arquivos órfãos também contam (o valor foi baixado, logo era público).

```bash
.venv/Scripts/python.exe -m ingestion.fred_first_seen
```

### `run_all`: ordem das fontes (Fase 5.3)

`bcb_sgs`, `bcb_focus`, `fred`, `fred_first_release`, `fred_first_seen`, `yahoo`, `news_google_rss`, `news_gdelt`. O `fred_first_seen` vem logo depois do `fred` e do `fred_first_release` porque lê os arquivos que o `fred` acabou de gravar.

### Yahoo Finance (yfinance 1.8.0)

- Sem chave. O `yfinance` raspa o endpoint de chart do Yahoo, que **não é oficial** e pode quebrar ou mudar sem aviso. Como a biblioteca não expõe o corpo HTTP, o bronze guarda o DataFrame devolvido serializado como registros (`ts` ISO com offset, OHLC, `adj_close`, `volume`), com a versão do `yfinance`, os parâmetros da chamada e o `history_metadata`.
- Usamos `auto_adjust=False` e `actions=False`, e guardamos `close` e `adj_close` (para FX e índices, os dois são iguais).
- Exceções: o módulo liga `yf.config.debug.hide_exceptions = False` uma vez, no import (é um config global do processo), porque o `raise_errors=True` foi depreciado na 1.8. Sem isso, o `yfinance` só loga o erro e devolve um DataFrame vazio. `YFPricesMissingError` (período fora do limite ou sem barras) e HTTP 404 (símbolo inexistente) não têm retry. O 404 é detectado pelo status da exceção (`exc.response.status_code`, `status_code`, `status` ou `code`); o texto `HTTP Error 404` na mensagem é só fallback. Os demais erros têm 4 tentativas com backoff.
- **As barras de 1h só existem para os últimos 730 dias.** Fora disso, a resposta é `"The requested range must be within the last 730 days"`. A carga intradiária começa em hoje − 729 dias e o histórico vai crescendo daí em diante, já que o bronze não apaga nada.
- **A barra do dia (ou da hora) corrente é parcial** e muda a cada execução; foi por isso que a 2ª execução teve `updated=1` no DXY. Em 26/11/2026, a barra do `^BVSP` veio com `open = high = low = 0` e `close` de 176.799 (+6% sobre a véspera, provavelmente errado). O silver deve **descartar barras com O/H/L = 0 e a barra do dia corrente**. O lookback (10 dias no diário, 3 no 1h) relê e corrige essas barras.
- **A barra diária do `USDBRL=X` segue o dia de Londres** (`exchangeTimezoneName = Europe/London`, de 00:00 a 00:00 UTC), não o horário da PTAX. Contra a PTAX venda, a diferença média do close é de 0,52% (p99 de 2,7%), com outliers: **em 26/10/2026 o Yahoo marcou 4,96 e a PTAX, 5,50** (−9,8%, tick ruim). O errado é o Yahoo: a PTAX de 26/10/2026 (venda 5,5007, depois de 5,0377 em 23/10 e antes de 5,3346 em 27/10) é dado real do BCB, conferido no Olinda (`CotacaoMoedaPeriodo`: abertura 5,6052, intermediários 5,4968/5,4503/5,4504, e o fechamento é a média dos quatro), no DEXBZUS (5,4415), nas barras de 1h do próprio Yahoo (5,52 a 5,42) e no EWZ (−20% no dia). Foi um choque de mercado, não erro de série. Para comparar com a PTAX, use o intradiário de 1h nas barras de 13h a 17h UTC (10h a 14h BRT, as janelas da PTAX). Em 26/11/2026 essas barras ficaram entre 5,725 e 5,749, e a PTAX fechou em 5,7446.
- `Volume` é sempre 0 em FX (`USDBRL=X`) e quase sempre 0 em `DX-Y.NYB`. No `^BVSP` é 0 em 40% das linhas, todas do histórico antigo.
- Antes de 1994, o `^BVSP` está em pontos de outra base (o menor close é 23,7). Cortar da mesma forma que a PTAX.

| ticker | o quê | fuso | começa |
|---|---|---|---|
| `USDBRL=X` | USD/BRL spot (1d e 1h) | Europe/London | 2003-12-01 (1h: últimos 730 dias) |
| `^BVSP` | Ibovespa | America/Sao_Paulo | 1993-04-27 |
| `EWZ` | ETF iShares MSCI Brazil (US$) | America/New_York | 2000-07-14 |
| `DX-Y.NYB` | DXY da ICE (6 moedas), complementa o DTWEXBGS amplo | America/New_York | 1971-01-04 |
| `^VIX` | VIX da Cboe (alimenta `vix` no gold desde a Fase 5.3) | America/Chicago | 1990-01-02 |
| `BZ=F` | Brent ICE, futuro contínuo de 1º vencimento, US$/barril (alimenta `brent_*`) | America/New_York | 2007-07-30 |
| `^TNX` | juro do Treasury de 10 anos da Cboe, em % (alimenta `dgs10`) | America/Chicago | 1962-01-02 |

#### Contratos

- `bronze.yahoo` (diário): PK `(ticker, date)`, em que `date` é a data da barra no fuso da bolsa. Colunas: `open`, `high`, `low`, `close`, `adj_close` (DOUBLE), `volume` (BIGINT), `currency`, `exchange_tz`, `record_raw` (JSON da barra, para detectar mudança), `source_file`, `loaded_at`. A chave usa a data e não o timestamp porque o Yahoo desloca o horário da barra diária no horário de verão.
- `bronze.yahoo_intraday`: PK `(ticker, interval, ts_utc)`, em que `ts_utc` é o início da barra em UTC. A coluna `date_local` guarda a data no fuso da bolsa; as demais colunas são iguais às do diário.

Bronze: `data/bronze/yahoo/interval=<1d|1h>/ticker=<ticker sanitizado>/<ts>_<inicio|max>_<fim>.json`. No nome, `^` vira `IDX_`, e `=` e `.` viram `_`.

### Regras para o silver

Achados do bronze que o silver (Fase 5) precisa tratar:

- **Ler do DuckDB (`bronze.*`), não dos JSON.** A pasta tem páginas e janelas órfãs (gravadas antes de um commit que falhou ou releituras sem mudança); a linhagem oficial é `source_file`.
- **Yahoo:** descartar barras com `open`, `high` ou `low` = 0 e barras com `close` fora de `[low, high]`; descartar também a barra do dia corrente (parcial).
- **Corte pré-Real:** `date >= 1994-07-01` para a PTAX (séries 1 e 10813) e para o `^BVSP`, que antes disso estão em moedas/bases antigas.
- **31/12 repetido:** na PTAX o 31/12 quase sempre repete o dia útil anterior (dia sem PTAX nova); não pode virar retorno zero.
- **Outlier 1994-07-01:** primeiro dia do Real (venda 1,0000 e compra 0,9000); excluir do spread/features ou marcar com flag.
- **Focus com 2 linhas em sábado:** há datas de sábado no Focus (ex.: IPCA anual em 08/07/2000, duas linhas, uma por ano de referência 2000 e 2001). Levar ao próximo dia útil (data de disponibilidade) antes de juntar ao calendário de dias úteis, sem duplicar a linha da segunda-feira.

### Nota sobre o DuckDB 2.x

O `con.register()` falha com `ResourceInUseException` ("connection has an unfinished result") quando o resultado do `execute()` anterior não foi lido até o fim, como depois de um `fetchone()` num `SELECT max(...)`. Por isso os módulos usam `fetchall()`, e o `bronze_upsert` executa o `BEGIN` antes do `register` (o `bcb_sgs.load_frame` agora usa o mesmo `bronze_upsert.run_in_transaction`; `bcb_sgs.upsert` é um wrapper fino sobre `bronze_upsert.upsert_rows`).

---

## Fase 4: notícias (nov/2026)

| Módulo | Fonte | Tabela(s) |
|---|---|---|
| `news_common.py` | modelo comum (chave, normalização de URL, carga em uma transação por arquivo, conexão curta com retry de lock) | — |
| `news_google_rss.py` | Google News RSS (sem chave), 9 queries temáticas PT/EN, uma requisição por query e dia | `bronze.news`, `bronze.news_query_hit`, `bronze.news_fetch_log` |
| `news_gdelt.py` | GDELT DOC 2.0 (sem chave): lista de artigos e timelines diárias de tom e volume | as mesmas + `bronze.news_gdelt_timeline` |

```bash
.venv/Scripts/python.exe -m ingestion.news_google_rss                      # incremental (último dia buscado - 1, dia do Pacífico)
.venv/Scripts/python.exe -m ingestion.news_google_rss --start 2026-09-28   # backfill por dia
.venv/Scripts/python.exe -m ingestion.news_gdelt                           # timelines + artigos incrementais (prazo padrão: 20 min)
.venv/Scripts/python.exe -m ingestion.news_gdelt --backfill-since 2024-01-01 --max-minutes 20   # retomável
.venv/Scripts/python.exe -m ingestion.news_gdelt --check-backfill --backfill-since 2024-01-01      # só diz se o log já chegou lá (sem requisição)
.venv/Scripts/python.exe -m ingestion.run_all --only news_google_rss news_gdelt --gdelt-max-minutes 15
```

Na linha de comando, cada requisição usa uma conexão curta com o DuckDB. Se outro processo estiver com o arquivo aberto, ela espera 15 s e tenta de novo, até 20 vezes (no Windows a mensagem é "File is already open in ..."). No `run_all` as fontes reaproveitam a conexão única. O `news_gdelt` é a última fonte da ordem padrão e roda com **prazo total** (`--gdelt-max-minutes`, padrão 20 min, com retries e esperas incluídos), porque o `run_all` segura o arquivo aberto durante esse tempo. O prazo começa quando a fonte começa: o `main()` abre o `news_gdelt.time_budget` só em volta dela e o passa adiante por contexto (sem variável global no `run_all`); `run_gdelt(con, max_minutes=...)` também aceita o prazo por parâmetro. No CI diário ele também pode rodar num passo separado (`--only news_gdelt`), ou ficar de fora listando as outras fontes no `--only`.

Falhas por query são isoladas nas duas fontes: a query que falha para, as outras seguem, e no fim sai `QueryFailures`. No GDELT há dois tipos:

| situação | efeito | código de saída |
|---|---|---|
| prazo esgotado | para de pedir, devolve o que já gravou | **0** (aviso no log) |
| throttling esgotado (429/5xx/timeout em todas as tentativas) | a query para; fica em `QueryFailures.throttled` | **0** (aviso; o próximo dia relê a partir do `news_fetch_log`) |
| erro real (query recusada, payload inválido, erro do DuckDB) | a query para; fica em `QueryFailures.real` | **1** |

No Google qualquer falha de query é erro real (exit 1); o Google não mostrou throttling.

### Google News RSS

- `https://news.google.com/rss/search?q=..&hl=pt-BR&gl=BR&ceid=BR:pt-419` (EN: `hl=en-US&gl=US&ceid=US:en`). RSS 2.0 lido com a biblioteca padrão (`xml.etree.ElementTree`).
- **Teto de 100 itens por requisição, sem paginação.** Por isso cada requisição cobre um dia (`after:D before:D+1`) com uma query estreita. `news_fetch_log.truncated` marca as janelas que bateram o teto (176 de 1.037 no backfill de 60 dias).
- **`after`/`before` são dias no fuso do Pacífico**: 08:00 a 08:00 UTC no inverno dos EUA (PST), 07:00 a 07:00 UTC no verão (PDT), as duas pontas inclusas. Em horário de Brasília, o dia D vai das 05:00 de D às 05:00 de D+1 no inverno dos EUA, e das 04:00 às 04:00 no verão. Dias vizinhos se sobrepõem, e o dedupe resolve.
- **Histórico ralo**: "dólar" teve cerca de 60 itens por dia em jun/2026, 6 em jun/2025 e 5 em jan/2024. O Google é a fonte recente; o histórico vem do GDELT.
- **A busca não é determinística**: reler o mesmo query/dia traz um conjunto parecido, mas diferente (Jaccard médio de 0,54 nas janelas truncadas e 0,70 nas outras). Reler aumenta a cobertura sem duplicar nada.
- O link é um redirecionador opaco (`news.google.com/rss/articles/<id>?oc=5`), o mesmo entre queries e edições. A URL do jornal não vem no feed e não a resolvemos. `<source url>` dá o nome e o site do veículo.
- O título termina em " - Veículo", e esse sufixo é removido (o original fica no `record_raw`). O `<description>` só repete título e veículo (é um `<a>` sem snippet), então `description` fica NULL. Item com URL inutilizável ou malformado (sem link, título ou `pubDate`, ou `pubDate` que não parseia) é descartado com WARNING e contado em `skipped` (log e resumo do CLI); ver "Itens malformados" abaixo. **O texto para o LLM é o título.** Não fazemos scraping.
- **`pubDate` instável**: o mesmo artigo veio com +9 h exatas em outra janela, no mesmo minuto. Por isso o `pubDate` fica fora do `record_raw`: uma mudança **só** do `pubDate` não atualiza a linha. Mas quando outro campo muda (título ou veículo alternando, ver abaixo), o upsert troca a linha inteira, e `published_at_utc`/`published_raw` passam a ser o `pubDate` daquela resposta. Ou seja, `published_at_utc` é "um `pubDate` que o Google deu", não necessariamente o primeiro. Os arquivos bronze guardam todas as versões.
- `pubDate` exatamente à meia-noite do Pacífico (08:00:00 UTC no inverno, 07:00:00 no verão) só tem a data: `published_precision = 'date'`, que é o caso de 72% das notícias.
- O Google às vezes alterna entre duas versões do título ou do veículo de um mesmo artigo (ex.: "Itatiaia" e "Rádio Itatiaia"). A linha é atualizada e vale a última versão vista. Reprocessar os 621 arquivos em ordem cronológica dá sempre o mesmo estado final, com 0 inserts.
- Sem bloqueio observado (15 requisições em 11 s); o módulo pausa 1 s entre requisições. O feed é para "uso pessoal, não comercial": este é um projeto de portfólio que só guarda links e títulos.
- Queries aposentadas (`RETIRED_QUERIES`, trocadas pelas versões `_v2`):

  | query | problema |
  |---|---|
  | `en_fed` | 34% de pessoas chamadas Powell (atletas etc.) |
  | `pt_risco_brasil` | "CDS" é o partido CDS-PP: 70% de política portuguesa |
  | `pt_fiscal` | cerca de 6% de orçamento de Portugal (OE2027) |
  | `pt_fed_eua` | "payroll" solto |

### GDELT DOC 2.0

- `https://api.gdeltproject.org/api/v2/doc/doc?query=..&mode=artlist&format=json&maxrecords=250&sort=datedesc&startdatetime=..&enddatetime=..` (UTC). O índice começa em 01/01/2017; sem datas, a busca cobre só os últimos 3 meses.
- **Rate limit**: a regra oficial é 1 requisição a cada 5 s, mas 70 a 80% das requisições recebem **HTTP 429** (texto "Please limit requests..."), mesmo com 30 s de intervalo ou depois de 90 s parado. As respostas levam de 10 a 35 s. Na prática, sai 1 requisição bem-sucedida a cada 1 a 4 minutos.
- **Retry em um nível só e prazo global**: o `_get` chama o `common.get_with_retry` para uma única tentativa e é o único laço de retry: até 8 chamadas HTTP por requisição (429, 5xx, erro de rede e o texto "please limit", também com HTTP 200; o transitório é reconhecido pela exceção tipada `common.RetriesExhausted`, não pelo texto da mensagem), com 15 a 60 s entre elas e pelo menos 6 s entre inícios de requisição. Um `Deadline` vale para a chamada inteira: timelines, incremental, backfill e cada espera de retry (o timeout da requisição também é limitado por ele). Ele vem de `--max-minutes` no CLI (padrão 20) e de `--gdelt-max-minutes` no `run_all`. Se a próxima espera passar do prazo, o módulo para na hora (`DeadlineReached`) em vez de esperar.
- **Reserva para os artigos**: as timelines rodam primeiro e, sob 429, gastariam o prazo inteiro. Com prazo de pelo menos 6 min (`MIN_SPLIT_MINUTES`), elas só podem usar metade do tempo que resta (`ARTICLES_RESERVE_SHARE = 0.5`, `timeline_deadline`); o que sobrar delas vai para os artigos. Com 20 min: timelines até 10 min, artigos pelo menos 10. Abaixo de 6 min não há divisão (uma requisição pode levar 90 s mais retries, e dividir deixaria as duas sem tempo). Com `--skip-articles` a reserva é 0.
- **O backfill de artigos é retomável**: anda para trás a partir da janela mais antiga do log, em janelas semanais, até `--backfill-since` ou o fim do prazo, e leva várias execuções: o de 2024–2026 roda no GitHub Actions (`.github/workflows/backfill_gdelt.yml`, 2 vezes por dia, ver `docs/automation.md`). `--check-backfill` informa, por query, a janela mais antiga coberta e os buracos de janela truncada, e imprime `backfill_done=true` quando um `--backfill-since` não faria mais nenhuma requisição de backfill. Uma query que só levou throttling no incremental ainda faz o backfill na mesma execução (antes ficava de fora, e sob 429 o backfill nunca andava); uma com erro real, não. **Janela truncada (teto de 250) não perde dado**: o `news_fetch_log` grava como início da janela o `seendate` mais antigo devolvido (a parte realmente coberta), o cursor do backfill anda só até ali e a janela daquela query cai pela metade (mínimo de 6 h). Em 27/11/2026 só havia artigos de 20 a 25/11.
- **Janela truncada no incremental também é relida**: quando uma janela do incremental bate o teto, o módulo pede de novo a parte mais antiga ainda não coberta (`[início, seendate mais antigo]`) até a resposta vir com menos de 250 (`_ingest_covering`). Se essa releitura não acontecer (prazo, 429, queda), sobra um buraco no `news_fetch_log` logo antes de uma janela `truncated`; a próxima execução acha esses buracos (`fetch_gaps`) e os relê antes do incremental.
- A resposta é gravada no bronze **antes** do parse, então uma resposta inesperada (texto de erro, JSON quebrado, captcha no Google) fica guardada para diagnóstico, com `record_count = null` e `parse_error` no metadata. Item com URL inutilizável (porta malformada, sem host) é descartado com aviso no log, sem derrubar a janela.
- **Itens malformados** (GDELT e Google, desde dez/2026): um artigo com `url` ou `title` vazio ou ausente, `seendate` que não parseia ou que nem é um objeto é **pulado com WARNING** e contado em `skipped` (`WindowStats.skipped`, linha de log da janela e `skipped=` no resumo por query do CLI). Antes, ele derrubava a janela, e como a janela é relida na execução seguinte, o mesmo artigo travava a query para sempre: no backfill do Actions (execuções 46830858997 e 46587481514), um artigo com `title: ''` (aplateia.com.br, seendate 2026-06-22 14:15, item #178 da janela de 2026-06-19 07:00, que bate no teto de 250) travou o `gd_br_mercado` em 2026-06-26, enquanto o `gd_en_brazil` seguia. O rigor fica onde protege os dados: um corpo que não é o documento esperado (texto de erro, JSON quebrado, `articles` que não é lista, XML que não é RSS) continua derrubando a janela, e também uma janela em que a **maioria** dos itens está malformada (mais de 50%, com pelo menos 5 itens: `news_common.check_bad_item_share`), porque isso indica mudança de formato, não um registro ruim. O item pulado continua no JSON bronze (a resposta inteira é gravada antes do parse). Um item pulado não vira linha no `bronze.news`, mas conta no `item_count` do `news_fetch_log`, e o `covered_start` de uma janela truncada ignora `seendate` inválido.
- Uma query que falha não derruba as outras: as que funcionaram são gravadas e o módulo levanta `QueryFailures` no fim. O código de saída segue a tabela acima: throttling e prazo esgotado dão **0** (aviso), só erro real dá 1. O `QueryFailures` leva o que já foi gravado em `.results`, e o CLI (GDELT e Google) imprime o resumo por query mesmo quando uma query falha.
- Sem resultado, a API devolve `{}`. Uma query inválida volta como texto puro (`GdeltQueryError`, sem retry). O corpo é lido com `json.loads(strict=False)` e guardado como texto no bronze.
- A artlist traz url, url_mobile, title, seendate, domain, language, sourcecountry e socialimage. **Não tem snippet nem tom.** `seendate` é a hora do rastreio (UTC, grade de 15 min), não a da publicação.
- **Acentos quebram a busca** ("dólar" trouxe páginas em inglês sobre tacos; `(dólar OR câmbio)` devolveu `{}`), e "dolar" sem acento pega páginas de forex em espanhol. As queries usam termos sem acento e específicos do Brasil (copom, selic, ibovespa, "banco central", haddad...) com `sourcecountry:brazil` ou `sourcelang:english`. A busca é no texto inteiro, então aparecem notícias fora do tema, e a relevância fica com o LLM.
- Cobertura brasileira em queda: `gd_br_mercado` tinha 119 artigos por dia em 2017 e 30 em 2026.
- **Timelines** (`timelinetone` = tom médio; `timelinevolraw` = número de artigos + `norm` = total indexado no dia): 1 ponto por dia UTC, e **uma requisição cobre de 2017 até hoje** (3.570 pontos). Os últimos 7 dias são relidos porque o dia corrente é parcial. **Em dia sem artigos o tom vem 0** (ex.: 228 dias em `gd_en_brazil`): use junto com `volraw` e trate como ausente quando a contagem for 0. O tom é o do dicionário do GDELT, não é sobre o real.
- **48 dias sem ponto nenhum**, os mesmos em todas as séries (entre 01/12/2017 e 17/11/2026; ex.: 01–02/12/2017, 20/10/2020, 23/03/2023, 15–16/06/2025). É lacuna do próprio GDELT (3.570 pontos em 3.618 dias): o silver trata como ausente, não como zero.
- **Atribuição**: os dados são do GDELT Project, de uso livre com citação. Qualquer página, painel ou README que mostre estes dados deve citar: "Dados de notícias: The GDELT Project (https://www.gdeltproject.org/)".

### Contratos

- `bronze.news`: PK `news_id` = sha256(`source|url_normalized`)[:32]. A normalização usa https, tira `www.`, o fragmento, os parâmetros de rastreio (utm_*, oc, fbclid...) e a barra final, e ordena os parâmetros. Colunas: `source`, `url`, `url_normalized`, `title`, `description`, `publisher`, `publisher_url`, `domain`, `language` (Google: hl do feed, `pt-BR`/`en-US`; GDELT: nome do idioma, `Portuguese`/`English`), `source_country`, `published_at_utc` (UTC sem fuso), `published_raw`, `published_precision` (`datetime`/`date`), `loaded_by_query_id`, `record_raw`, `source_file`, `loaded_at`. A mesma notícia em várias queries vira uma linha só; nas duas fontes, duas linhas (dedupe no silver).
- `bronze.news_query_hit`: PK `(news_id, query_id)`, mais `source`, `hit_raw` (constante, nunca atualiza), `source_file` e `loaded_at` (primeira vez que a query viu a notícia).
- `bronze.news_fetch_log`: PK `(source, query_id, window_start_utc, window_end_utc, fetched_at_utc)`, mais `query_text`, `http_status`, `item_count`, `truncated` e `source_file`. Uma linha por requisição.
- `bronze.news_gdelt_timeline`: PK `(query_id, mode, series, date)`, mais `value`, `norm` (só no volume), `record_raw`, `source_file` e `loaded_at`.

Arquivos bronze: `data/bronze/news_google_rss/query=<id>/<ts>_<dia>.json`, `data/bronze/news_gdelt/query=<id>/<ts>_<ini>_<fim>.json` e `data/bronze/news_gdelt_timeline/query=<id>/mode=<m>/<ts>_<ini>_<fim>.json`, com `{"metadata", "response": {"format", "body"}}` e o corpo original como texto.

### Regras para o silver/gold (notícias)

- Descartar notícias cuja única query está em `RETIRED_QUERIES`.
- Sem olhar o futuro: uma notícia com precisão `date` do dia D (dia do Pacífico, que termina às 05:00 BRT de D+1 no inverno dos EUA e às 04:00 BRT no verão) só entra como feature de D+1. Nas coletadas ao vivo, a disponibilidade segura é `news_query_hit.loaded_at`.
- Juntar as fontes por título normalizado + dia. Padronizar `language`.
- Usar `news_fetch_log` para distinguir dia sem notícia de dia não buscado. Dia com `truncated` está incompleto.
- Tom do GDELT com `volraw = 0` é ausente, não neutro. Os 48 dias sem ponto nas timelines também são ausentes.
- `news_fetch_log.window_start_utc` do GDELT é o início **coberto**: numa janela truncada é o `seendate` mais antigo devolvido, não o início pedido (que fica no metadata do arquivo bronze).
