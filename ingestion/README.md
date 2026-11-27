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

### Yahoo Finance (yfinance 1.8.0)

- Sem chave. O `yfinance` raspa o endpoint de chart do Yahoo, que **não é oficial** e pode quebrar ou mudar sem aviso. Como a biblioteca não expõe o corpo HTTP, o bronze guarda o DataFrame devolvido serializado como registros (`ts` ISO com offset, OHLC, `adj_close`, `volume`), com a versão do `yfinance`, os parâmetros da chamada e o `history_metadata`.
- Usamos `auto_adjust=False` e `actions=False`, e guardamos `close` e `adj_close` (para FX e índices, os dois são iguais).
- Exceções: o módulo liga `yf.config.debug.hide_exceptions = False` uma vez, no import (é um config global do processo), porque o `raise_errors=True` foi depreciado na 1.8. Sem isso, o `yfinance` só loga o erro e devolve um DataFrame vazio. `YFPricesMissingError` (período fora do limite ou sem barras) e HTTP 404 (símbolo inexistente) não têm retry. O 404 é detectado pelo status da exceção (`exc.response.status_code`, `status_code`, `status` ou `code`); o texto `HTTP Error 404` na mensagem é só fallback. Os demais erros têm 4 tentativas com backoff.
- **As barras de 1h só existem para os últimos 730 dias.** Fora disso, a resposta é `"The requested range must be within the last 730 days"`. A carga intradiária começa em hoje − 729 dias e o histórico vai crescendo daí em diante, já que o bronze não apaga nada.
- **A barra do dia (ou da hora) corrente é parcial** e muda a cada execução; foi por isso que a 2ª execução teve `updated=1` no DXY. Em 26/11/2026, a barra do `^BVSP` veio com `open = high = low = 0` e `close` de 176.799 (+6% sobre a véspera, provavelmente errado). O silver deve **descartar barras com O/H/L = 0 e a barra do dia corrente**. O lookback (10 dias no diário, 3 no 1h) relê e corrige essas barras.
- **A barra diária do `USDBRL=X` segue o dia de Londres** (`exchangeTimezoneName = Europe/London`, de 00:00 a 00:00 UTC), não o horário da PTAX. Contra a PTAX venda, a diferença média do close é de 0,52% (p99 de 2,7%), com outliers: **em 26/10/2026 o Yahoo marcou 4,96 e a PTAX, 5,50** (−9,8%, tick ruim). Para comparar com a PTAX, use o intradiário de 1h nas barras de 13h a 17h UTC (10h a 14h BRT, as janelas da PTAX). Em 26/11/2026 essas barras ficaram entre 5,725 e 5,749, e a PTAX fechou em 5,7446.
- `Volume` é sempre 0 em FX (`USDBRL=X`) e quase sempre 0 em `DX-Y.NYB`. No `^BVSP` é 0 em 40% das linhas, todas do histórico antigo.
- Antes de 1994, o `^BVSP` está em pontos de outra base (o menor close é 23,7). Cortar da mesma forma que a PTAX.

| ticker | o quê | fuso | começa |
|---|---|---|---|
| `USDBRL=X` | USD/BRL spot (1d e 1h) | Europe/London | 2003-12-01 (1h: últimos 730 dias) |
| `^BVSP` | Ibovespa | America/Sao_Paulo | 1993-04-27 |
| `EWZ` | ETF iShares MSCI Brazil (US$) | America/New_York | 2000-07-14 |
| `DX-Y.NYB` | DXY da ICE (6 moedas), complementa o DTWEXBGS amplo | America/New_York | 1971-01-04 |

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
