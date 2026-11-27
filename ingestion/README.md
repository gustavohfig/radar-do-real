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
