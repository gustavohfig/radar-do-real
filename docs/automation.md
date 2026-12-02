# Automação diária (Fase 9)

A rotina roda no GitHub Actions (`.github/workflows/daily.yml`), nas noites de segunda a sexta (horário de Brasília). Ela coleta os dados do dia, reconstrói o silver e o gold, classifica as notícias novas, gera a previsão de 1 e 5 dias úteis com a explicação, exporta os dados do painel e guarda o estado para a execução seguinte. O `ci.yml` roda os testes de unidade e o `dbt parse` a cada push ou PR na `main`.

## Horário

Cron principal `"17 22 * * 1-5"`: **22:17 UTC = 19:17 de Brasília**, segunda a sexta (o Brasil não tem horário de verão desde 2019). Há também crons de reserva pela madrugada, que só trabalham se faltar a previsão (ver "Execuções de reserva").

| evento | horário (UTC) | por que importa |
|---|---|---|
| PTAX de fechamento (BCB) | ~16:00–16:30 | é a âncora do dia D; sem ela não existe linha D no gold |
| fechamento da B3 (^BVSP) | 20:00–21:00 | barra D completa (o gold de D só usa D-1, mas assim a barra já fica certa) |
| fechamento de NY e Cboe (EWZ, DXY, ^VIX, ^TNX) | 21:00 no inverno dos EUA, 20:00 no verão | idem |
| H.15 do Fed no FRED (DFF, DGS2) | ~20:15–21:15 | a auditoria `fred_first_seen` conta o dia em que **nós** baixamos o dado |
| meia-noite em Brasília | 03:00 | o `first_seen_at` é comparado pela data BRT do download |

Por que esse horário:

- O `dbt/README.md` exige que a rotina rode **depois das divulgações dos EUA**. A regra do FRED é "2º dia útil dos EUA depois da observação", e o teste `assert_fred_first_seen_before_available` reprova se o 1º download acontecer tarde demais. Rodando às 19h BRT, o dado publicado no dia é baixado no mesmo dia BRT, e sobra cerca de 1 dia útil de folga.
- O minuto 17 é proposital: o GitHub atrasa os crons marcados na hora cheia (às vezes 30 min ou mais). Mesmo com 1 hora de atraso e 30 min de execução, a rotina termina bem antes da meia-noite BRT.
- Em feriado brasileiro não há PTAX nova: o gold não ganha linha e o `ml.daily` é idempotente (não grava nada novo). A rotina roda mesmo assim, porque os dados dos EUA e as notícias continuam saindo.

### Execuções de reserva (o GitHub atrasa o cron)

O GitHub não garante o horário do `schedule`. Em 30/11/2026 o cron das 22:17 UTC só começou às 10:56 UTC do dia seguinte (+12h39). Em 01/12 começou às 17:28 UTC de 02/12 (~+19 h): a PTAX de 02/12 já tinha saído, a execução gerou `as_of = 02/12` e a previsão com dados de 01/12 **nunca foi feita** (buraco no painel). Atraso de várias horas é do lado do GitHub: os crons do backfill também atrasaram, sem disputa de `concurrency`.

Para a previsão de D sair a tempo de contar como **ao vivo** (antes da PTAX de D+1, 13:00 BRT = 16:00 UTC), o `daily.yml` tem dois crons:

| cron | horários | o que faz |
|---|---|---|
| `17 22 * * 1-5` (principal, igual a `PRIMARY_CRON` no `env`) | 19:17 BRT, seg–sex | sempre roda a rotina inteira, como antes (inclusive em feriado: é o download diário que o `fred_first_seen` usa) |
| `17 1,4,7,10,13 * * 2-6` (reserva) | 22:17, 01:17, 04:17, 07:17 e 10:17 BRT | depois da meia-noite UTC o dia da semana UTC é um à frente do BRT, por isso ter–sáb = noites de seg–sex em Brasília. O de 13:17 UTC é a última chance: ~20 min de execução terminam antes das 16:00 UTC |

O job `gate` (`scripts/daily_gate.py`, só biblioteca padrão, ~10 s, sem estado e sem segredo) decide antes de tudo:

- `workflow_dispatch` ou cron principal: roda sempre;
- cron de reserva: **pula** (os jobs `pipeline` e `publish` ficam `skipped`) quando o `as_of_date` do `site_data/latest.json` publicado na branch `data` já é ≥ a data da PTAX mais recente no SGS (série 1, a mesma fonte do gold). A branch `data` só anda em execução verde, então "publicado" quer dizer "feito por uma execução em que todos os passos obrigatórios passaram". O `latest.json` é lido pela API de conteúdo do GitHub (sem o cache do raw);
- qualquer falha de consulta (BCB fora, WAF, API do GitHub, arquivo ausente): **roda** (falha aberta: uma execução a mais é barata e idempotente; uma previsão perdida não volta).

Assim a reserva também serve de nova tentativa quando a execução principal fica vermelha antes de publicar o painel (dbt, `ml.daily` ou export com falha).

**Idempotência de uma execução repetida para o mesmo `as_of`** (verificada em 02/12/2026 rodando `ml.daily --provider template` duas vezes numa cópia do banco: 0 previsões novas, 0 desfechos novos, explicações "já existe (mesmo payload)", 0 chamadas ao LLM):

- `ml.daily`: `INSERT OR IGNORE` na chave `(as_of_date, horizon, model_version)`; desfechos também `INSERT OR IGNORE`. A explicação só é refeita se o `payload_sha` mudou, se a anterior foi template por falha do provedor (quota, rede) ou se o prompt mudou;
- `classify_news`: só manda ao Gemini notícias ainda sem rótulo nesta `prompt_version`;
- `app.export`: gravação byte a byte idêntica quando o conteúdo não muda; o `publish` não empurra a branch `data` se a árvore for a mesma;
- **o que não é idempotente**: se o histórico do gold mudar entre duas execuções (revisão do Yahoo ou do FRED, mudança no dbt), o `train_data_sha` muda e entra **outra** `model_version` para o mesmo `as_of` (no banco local, 26/11 tem 3 versões por horizonte), com nova explicação (até 2 chamadas ao Gemini). O portão evita isso nas reservas, porque elas só rodam quando falta a previsão;
- o estado (~56 MB) é publicado de novo em toda execução que roda por inteiro, mesmo sem mudança. Com o portão, só quando há trabalho de verdade.

Custo de uma reserva que pula: um job de ~10 s, 1 GET no BCB e 1 na API do GitHub. Custo de uma reserva que roda: igual ao da execução principal (15–20 min de runner, grátis em repositório público; 0 a 4 chamadas ao Gemini; ~56 MB de upload do estado).

Alternativas descartadas:

- **Serviço de cron externo grátis chamando `workflow_dispatch`**: o `workflow_dispatch` começa na hora, mas exige um token pessoal (PAT) com permissão de Actions guardado fora do GitHub, num serviço de terceiro. É um segredo com poder de escrita no repo fora do nosso controle.
- **Auto-disparo (`repository_dispatch` ou `workflow_dispatch` pelo `GITHUB_TOKEN`)**: é permitido, mas alguém precisa estar rodando para disparar. A cadeia "a execução dispara a próxima" depende de um job esperando horas (desperdício e limite de 6 h por job) ou do próprio cron atrasado, que é o problema.
- **Recuperar o dia perdido**: a reserva não recria uma previsão que já perdeu o prazo. Gerar `ml.daily --date D` depois seria retroativo (fora do placar) e exige garantir que o treino só use alvos conhecidos até D; fica como melhoria futura.

## Passos

Job `gate` (token só de leitura, checkout esparso só do `scripts/daily_gate.py`): decide se a execução roda ou vira no-op (ver "Execuções de reserva"). O `pipeline` tem `needs: gate` e `if: ${{ !cancelled() && needs.gate.outputs.run != 'false' }}`: só um `run=false` explícito pula a rotina. Se o próprio `gate` quebrar (checkout, runner), a saída fica vazia e o `pipeline` roda mesmo assim (falha aberta), então a execução principal das 22:17 nunca se perde por causa do portão. O `publish` continua com `always() && needs.pipeline.outputs.publish_state == 'true'`: pipeline pulado ou que não chegou a decidir deixa a saída vazia, e nada é publicado.

Job `pipeline` (token só de leitura):

| # | passo | falha... |
|---|---|---|
| 1 | Python 3.12 com cache de pip e `pip install -r requirements.txt` | para a rotina |
| 2 | **Restaurar o estado** da release `data-latest` (`scripts/state.py unpack` confere o sha256 e `verify` abre o banco) | para a rotina; nada é publicado |
| 3 | Ingestão principal: `run_all --only bcb_sgs bcb_focus fred fred_first_release fred_first_seen yahoo` | **obrigatório**: a rotina continua (as outras fontes já foram gravadas), mas a execução fica vermelha |
| 4 | Ingestão de notícias: `run_all --only news_google_rss news_gdelt --gdelt-max-minutes 8` | **opcional**: só aviso |
| 5 | `dbt build --target prod` (da raiz, `--project-dir dbt --profiles-dir dbt`) | obrigatório; pula previsão e painel |
| 6 | Classificação das notícias novas: `enrichment.classify_news --since <hoje-3> --no-fallback` (sem `GEMINI_API_KEY`, é pulada) | opcional: só aviso |
| 7 | `ml.daily --no-fallback` com `LLM_FALLBACK_OLLAMA=false` (previsão, desfechos e explicação; sem chave, a explicação sai pelo template) | obrigatório; pula o painel |
| 8 | Baixa a pasta `site_data/` anterior da branch `data` (branch inexistente = 1ª publicação; erro de rede = falha) e roda `python -m app.export --out site_data` (pulado com aviso se `app/export.py` não existir) | obrigatório |
| 9 | `state.py pack --checkpoint` e `state.py verify --baseline <manifesto restaurado>` | nada é publicado |
| 10 | Decide o que publicar, escreve o resumo da execução e sobe os artefatos (`state`, `site_data`, `debug`) | — |

Job `publish` (token com `contents: write`, só ele): sobe o estado na release e o painel na branch `data`.

Proteções: `concurrency` (`daily-pipeline`, sem cancelar a execução em andamento, então duas nunca escrevem ao mesmo tempo), `timeout-minutes` (75 no pipeline e 15 no publish) e `permissions: contents: read` no workflow inteiro, com `write` só no job `publish`. Os segredos ficam no `env` dos passos que os usam, não no job. O checkout do `pipeline` usa `persist-credentials: false`. Nenhum `run:` interpola `${{ ... }}`: entradas do `workflow_dispatch` chegam ao script por `env`, e o `gdelt_minutes` é validado com a regex `^[0-9]+([.][0-9]+)?$` (senão o passo falha).

## Persistência do estado

O runner é efêmero. O estado fica como **assets de uma GitHub Release fixa**, `data-latest` (pré-release, para nunca aparecer como "Latest" do código):

| asset | conteúdo | quando é trocado |
|---|---|---|
| `radar_state.tar.gz` | `data/radar.duckdb`, `data/llm_cache/llm_cache.sqlite` (cache e `call_log` do LLM; o orçamento diário do Gemini é contado ali), `data/ml/metrics_latest.json` e o `state_manifest.json` | toda execução cujo banco passou no `verify` |
| `radar_state_green.tar.gz` | o mesmo arquivo | só quando **todos** os passos obrigatórios passaram (ponto de rollback) |
| `state_manifest.json` | tamanho e sha256 de cada arquivo, contagem de linhas de `bronze.*`, `enrichment.*` e `forecast.*`, último dia do gold, versão do DuckDB, commit e id da execução | junto com o `radar_state.tar.gz`, **sempre por último** |

**Ordem do upload**: o `gh release upload` de dois assets não é atômico. Os dois publicadores (`daily` e `backfill_gdelt`) sobem primeiro o(s) `.tar.gz` e depois, numa chamada separada, o `state_manifest.json`. Se a execução morrer no meio, a release fica com o pacote novo e o manifesto velho, nunca o contrário. Isso não atrapalha o restore: o `unpack` confere o pacote contra o manifesto **de dentro dele** (`--manifest-out` grava esse manifesto), e o `state_manifest.json` solto na release é só para consulta e para o *compare-and-swap* do backfill. Na execução seguinte do `daily`, os dois voltam a bater.

Tamanhos medidos em 27/11/2026: `data/radar.duckdb` = 164,6 MB, compactado em **51,6 MB** (tar.gz nível 6, ~9 s; o zstd -10 daria 49,6 MB e não compensa uma dependência a mais, porque o tar.gz roda com a biblioteca padrão também no Windows do bootstrap). Cache do LLM = 0,1 MB; `metrics_latest.json` = 0,1 MB. O limite por asset é 2 GB.

### Por que o estado é publicado mesmo com falha

O `verify` reprova (e nada é publicado) quando o banco não abre, o WAL não foi incorporado, alguma tabela de `bronze`, `enrichment` ou `forecast` sumiu ou perdeu linhas, ou o último dia do gold voltou para trás ou sumiu. Fora isso, o estado é publicado **mesmo que uma fonte ou o dbt tenham falhado**:

- As gravações do bronze são transacionais e só inserem ou atualizam (upsert). Uma fonte que falha não deixa o banco corrompido, só deixa de avançar. O silver e o gold são reconstruídos pelo dbt a cada execução.
- `bronze.fred_first_seen` é **só de inserção** e grava o 1º download de cada observação do FRED. Se a rotina descartasse o estado do dia, a próxima execução baixaria o mesmo dado um dia depois, com um `first_seen_at` mais tarde para sempre, e o teste `assert_fred_first_seen_before_available` poderia reprovar todas as execuções seguintes. Publicar o que foi baixado evita esse efeito em cadeia.
- O `radar_state_green.tar.gz` só avança com tudo verde. Se uma mudança de código gravar dados ruins, dá para voltar ao último estado bom (ver "Como depurar").

**O que o `verify` não pega**: um valor errado gravado por upsert (a contagem de linhas não muda). A proteção contra isso é o `radar_state_green.tar.gz`, que só avança quando o dbt (com os testes de dados) e o `ml.daily` passaram. O painel também só é publicado nesse caso.

A execução fica **vermelha** sempre que um passo obrigatório falha, então o dono recebe o e-mail do GitHub.

### Bronze JSON fora do estado

Os arquivos de `data/bronze/` (198 MB, 1.291 arquivos em 27/11/2026, dos quais 100 MB do Focus e 62 MB do Google News) **não** entram no estado. O motivo é que nenhuma etapa diária depende deles: a linhagem oficial é a coluna `source_file` das tabelas `bronze.*`, e toda ingestão é incremental a partir da última data **na tabela**, não da pasta.

Consequências:

- **`fred_first_seen`**: ele varre `data/bronze/fred/series=*/*.json`. No runner, a pasta só tem os arquivos baixados **no próprio dia**, que são exatamente os que podem trazer observações novas. A tabela é só de inserção, então o que já estava gravado fica como estava. A auditoria continua valendo (o próprio módulo já previa esse caso na docstring).
- **Linhagem**: a partir da 1ª execução no Actions, o `source_file` das linhas novas aponta para um arquivo que só existe no artefato `debug` daquela execução (o artefato guarda a pasta `data/bronze/` do dia e expira em 14 dias). O histórico anterior continua na máquina local do dono. Para guardar o bronze para sempre, a alternativa grátis é subir o `data/bronze/` do dia como um asset datado numa release de arquivo (por exemplo, `bronze-2026`), com limite de 1.000 assets por release.
- **Reprocesso a partir dos JSON** (`ingestion/README.md`: "reprocessar a partir dos arquivos deve ser idempotente") só é possível com os arquivos locais e os artefatos ainda válidos.

## Dados do painel (branch `data`)

O `app.export` grava `site_data/` (latest.json, history.parquet, ptax.parquet, backtest.json, news.parquet e meta.json). O painel só é publicado quando a execução foi toda verde (o mesmo critério do `radar_state_green.tar.gz`), para nunca mostrar uma previsão feita sobre dados velhos. O job `publish` monta um repositório git com a **pasta** `site_data/` na raiz, faz **um único commit** do `github-actions[bot]` e dá force-push só para `refs/heads/data`. A branch é órfã e tem sempre um commit, sem histórico (o histórico das previsões está dentro dos próprios arquivos). A `main` nunca recebe push da rotina.

- Antes do export, a pasta `site_data/` anterior é baixada da branch `data`. Assim o `meta.json` mantém a hora da exportação anterior quando nada mudou, e o push é pulado se a árvore for idêntica.
- O Streamlit Cloud lê `https://raw.githubusercontent.com/gustavohfig/radar-do-real/data/site_data/<arquivo>` (o raw tem cache de alguns minutos).

## Segredos

| segredo | usado em | sem ele |
|---|---|---|
| `FRED_API_KEY` | ingestão principal (FRED e ALFRED) | `fred` e `fred_first_release` falham: execução vermelha, estado publicado |
| `GEMINI_API_KEY` | classificação das notícias e explicação do `ml.daily` | a classificação é pulada e a explicação sai pelo template |

Os segredos entram só via `${{ secrets.* }}` no `env` do passo. O GitHub mascara os valores no log, e os módulos nunca imprimem a chave (`redact_url`). O `GITHUB_TOKEN` é o automático da execução.

## Backfill do GDELT no Actions (temporário)

O `.github/workflows/backfill_gdelt.yml` termina o backfill de artigos do GDELT até **2024-01-01** sem depender da máquina do dono. Em 28/11/2026 o bronze tinha artigos só de set–nov/2026. A ~14 respostas OK por hora (70–80% de 429), chegar a 2024 leva umas 20 execuções de 50 min, ou seja, cerca de 10 dias com 2 execuções por dia.

| item | como é |
|---|---|
| horário | `cron: "41 16,19 * * *"`: 16:41 e 19:41 UTC (13:41 e 16:41 BRT) todo dia. Fica depois da última reserva do `daily` (13:17 UTC) e do prazo da previsão ao vivo (PTAX do dia, 16:00 UTC), e uma execução de até 65 min termina por volta de 20:50, antes da principal (22:17 UTC). Também roda por `workflow_dispatch` (`max_minutes`, validado com regex e entre 1 e 55; `skip_publish`) |
| portão | job `gate` (~10 s, fora do grupo de concorrência) com `scripts/backfill_gate.py`, que reaproveita o `decide()` e as consultas do `scripts/daily_gate.py` (sem alterá-lo). Em execução agendada, o backfill **não roda** quando o painel ainda não tem a previsão da PTAX mais recente **anterior a hoje** (BRT), ou seja, quando uma reserva do `daily` ainda teria trabalho. A PTAX de hoje fica de fora de propósito, porque a previsão dela só sai às 22:17. Sem isso, o backfill nunca rodaria em dia útil. Falha de consulta (BCB ou GitHub) também faz o backfill ceder a vez, já que o `daily_gate` falha aberto ("roda"). `workflow_dispatch` sempre passa |
| passos | portão → restaurar o `radar_state.tar.gz` (igual ao `daily`) → `news_gdelt --check-backfill` → `news_gdelt --skip-timelines --backfill-since 2024-01-01 --max-minutes 50` → `state.py pack --checkpoint` + `verify --baseline` → job `publish` |
| o que publica | **só** `radar_state.tar.gz` e `state_manifest.json` na `data-latest`. O `radar_state_green.tar.gz` e a branch `data` (painel) ficam como estão: essa execução não roda dbt, `ml.daily` nem export, então não é um estado "todos os passos passaram" |
| o que o `daily` seguinte restaura | o `radar_state.tar.gz` publicado aqui: o mesmo banco, com mais linhas em `bronze.news`, `bronze.news_query_hit` e `bronze.news_fetch_log`. O incremental do `daily` continua do `max(window_end)` do log (o backfill também roda o incremental antes de andar para trás), e o `dbt build` do `daily` não depende de notícias |
| concorrência | os jobs `backfill` e `publish` (não o `gate`) ficam no grupo `daily-pipeline`, no nível do job, com `cancel-in-progress: false`: nunca rodam junto com o `daily`. Como o grupo é por job, um `daily` pode entrar entre o `backfill` e o `publish`. Por isso o `publish` faz *compare-and-swap* sobre **duas** coisas gravadas no restore: a identidade do asset `radar_state.tar.gz` (`id` + `updated_at` pela API de releases; um `--clobber` cria um asset novo) e o `state_manifest.json` da release (comparado como JSON: ordem de chaves e espaços não importam). O restore lê a identidade antes e depois do download e falha se ela mudou no meio. Se qualquer uma das duas mudou até o `publish`, um `daily` publicou no meio (talvez pela metade: pacote novo com manifesto velho, caso que só o manifesto não pegaria); aí o backfill não sobrescreve, deixa um aviso e a próxima execução refaz as janelas. O backfill também sobe o pacote primeiro e o manifesto por último |
| throttling × erro | 429 e prazo esgotado dão exit 0 (verde). Erro real do GDELT (query recusada, payload inválido, DuckDB) deixa a execução **vermelha**, mas o estado ainda é publicado se o `verify` passar: cada janela é uma transação, então o que foi baixado fica. `verify` reprovado = nada publicado |
| segurança | token `contents: read` no job que fala com o GDELT, checkout com `persist-credentials: false`, `contents: write` só no `publish`, nenhum `${{ }}` dentro de `run:` (entradas vão por `env`), sem segredos (o GDELT não tem chave), as mesmas versões de actions do `daily` |
| artefatos | `state` e `restored-manifest` (3 dias; tem o `state_manifest.json` da release e o `restored_asset.txt` com a identidade do pacote, ambos lidos no restore) e `debug` (7 dias, só `data/bronze/news_gdelt/` da execução) |

**Fila do grupo de concorrência**: com `cancel-in-progress: false`, o GitHub guarda **uma** execução pendente por grupo, e a mais nova cancela a pendente mais antiga. Por isso o portão fica fora do grupo: um backfill agendado nem entra na fila enquanto o painel estiver devendo uma previsão, e assim não pode cancelar uma reserva do `daily`. O que sobra:
- um `publish` que entra na fila enquanto um `daily` roda e uma reserva já espera cancela essa reserva. É raro, porque com a previsão em dia a reserva é um no-op de segundos;
- o `workflow_dispatch` pula o portão, então não dispare o backfill à mão entre ~21:00 e 23:30 UTC de dia útil, nem quando o painel estiver atrasado.

**Rollback**: restaurar o `green` (`daily` com `restore_from=green`) descarta o backfill feito depois do último `green`. Não se perde nada de vez: o backfill retoma do `min(window_start)` do log e refaz essas janelas.

**Classificação**: o `daily` só classifica notícias dos últimos 3 dias (`--since <hoje-3>`). Os artigos antigos do backfill ficam sem rótulo até alguém rodar `enrichment.classify_news --since 2024-01-01` (com o orçamento do Gemini em mente).

**Quando terminar**: a 1ª execução em que o log já alcança 2024-01-01 em todas as queries, sem buracos de janela truncada, vira um no-op rápido. Ela escreve `backfill_done=true` no log e um `::notice::`, e não faz requisição nem publica nada. Para conferir à mão: `python -m ingestion.news_gdelt --check-backfill --backfill-since 2024-01-01`. Aí **remova o workflow** (`git rm .github/workflows/backfill_gdelt.yml`, ou desligue em Actions → backfill_gdelt → Disable workflow) e atualize o ROADMAP.

## Custos

Zero. O repositório é público, então os minutos do Actions, o armazenamento dos artefatos e o cache do pip não são cobrados. Releases e branches não têm custo. O Gemini roda no free tier: 2 a 4 requisições por dia na explicação, mais 1 lote a cada 25 notícias novas na classificação, dentro do `GEMINI_DAILY_BUDGET` (200). Não há Ollama no runner.

Tempo medido numa simulação local dos passos (27/11/2026, máquina do dono, clone limpo com cópia do estado, GDELT com prazo de 3 min, sem Gemini): **530 s no total**. Ingestão principal 191 s (quase tudo pausa entre séries do BCB), notícias 238 s, `dbt build` 77 s (170 nós, todos PASS), `ml.daily --no-explain` 10 s, `app.export` 3 s, `pack` + `verify` 11 s. Com o prazo de 8 min do GDELT, a explicação pelo Gemini e o `pip install`, espere de 15 a 20 min no runner, bem abaixo do `timeout-minutes: 75`. O `data/bronze/` de um dia teve 64 arquivos e 3,1 MB; o estado empacotado depois da execução ficou com 55,8 MB.

## Primeira vez (dono do repositório)

```bash
# 1. segredos (o gh pede o valor no terminal; nada fica no histórico do shell)
gh secret set FRED_API_KEY   -R gustavohfig/radar-do-real
gh secret set GEMINI_API_KEY -R gustavohfig/radar-do-real

# 2. estado inicial: confira primeiro, depois suba (nenhum outro processo pode estar usando data/radar.duckdb)
.venv/Scripts/python.exe scripts/bootstrap_release.py --dry-run
.venv/Scripts/python.exe scripts/bootstrap_release.py

# 3. primeiro disparo, sem publicar nada (teste)
gh workflow run daily.yml -R gustavohfig/radar-do-real -f skip_publish=true -f gdelt_minutes=5
gh run watch -R gustavohfig/radar-do-real
```

O `gh workflow run` (e o botão "Run workflow") só funciona depois que o `daily.yml` estiver na `main`. Depois que o teste passar, dispare de novo sem `skip_publish` (ou espere o cron).

## Como rodar manualmente

- Pela interface: Actions → daily → Run workflow. Entradas: `skip_publish` (roda tudo e não publica), `restore_from` (`latest` ou `green`) e `gdelt_minutes`.
- Pelo terminal: `gh workflow run daily.yml -R gustavohfig/radar-do-real` (com `-f chave=valor` para as entradas).
- Localmente, a mesma sequência, na raiz e com o `.venv`:

```bash
.venv/Scripts/python.exe -m ingestion.run_all --only bcb_sgs bcb_focus fred fred_first_release fred_first_seen yahoo
.venv/Scripts/python.exe -m ingestion.run_all --only news_google_rss news_gdelt --gdelt-max-minutes 8
.venv/Scripts/python.exe -m dbt.cli.main build --project-dir dbt --profiles-dir dbt --target prod
.venv/Scripts/python.exe -m enrichment.classify_news --since 2026-11-24 --no-fallback
.venv/Scripts/python.exe -m ml.daily --no-fallback
.venv/Scripts/python.exe -m app.export --out site_data
```

## Como depurar

- **Resumo da execução**: a página da execução mostra uma tabela com o resultado de cada passo e o que foi publicado.
- **Artefatos**: `debug` (14 dias) traz `dbt/target/run_results.json`, `dbt/logs/` e o `data/bronze/` do dia, que tem as respostas cruas, incluindo páginas de erro e bloqueio; `state` (3 dias) traz o estado empacotado.
- **Reproduzir o estado do runner na sua máquina** (numa pasta separada, nunca por cima do seu `data/`):

```bash
gh release download data-latest -R gustavohfig/radar-do-real -p radar_state.tar.gz -D /tmp/estado
.venv/Scripts/python.exe scripts/state.py --root /tmp/copia-do-repo unpack /tmp/estado/radar_state.tar.gz
```

  O `unpack` extrai numa pasta temporária, confere o sha256 de cada arquivo contra o manifesto (que precisa listar exatamente os arquivos do pacote) e só então move os arquivos para o lugar. Ele se recusa a sobrescrever arquivos existentes ou um `radar.duckdb.wal` velho; com `--force`, sobrescreve e apaga o WAL velho.
- **Rollback** para o último estado todo verde: dispare com `restore_from=green`, ou troque o asset:

```bash
gh release download data-latest -R gustavohfig/radar-do-real -p radar_state_green.tar.gz -D rollback
mv rollback/radar_state_green.tar.gz rollback/radar_state.tar.gz
gh release upload data-latest rollback/radar_state.tar.gz -R gustavohfig/radar-do-real --clobber
```

  Atenção: o rollback descarta tudo o que foi gravado entre o green e o latest, incluindo o `bronze.fred_first_seen` desses dias. O FRED será baixado de novo com uma data de 1º download mais tarde, e a auditoria `assert_fred_first_seen_before_available` pode reprovar essas observações.

### Fontes que podem bloquear IPs de runner

| fonte | risco | tratamento |
|---|---|---|
| BCB SGS e Olinda (Focus) | o WAF bloqueia rajadas e responde HTTP 200 com HTML; IPs de nuvem (Azure, onde rodam os runners) podem ser bloqueados de vez | retry com backoff (6 tentativas, até 5 min), 20 s entre séries e 120 s depois de uma falha; falha isolada por série. Se for bloqueio permanente, a PTAX não avança, o gold não ganha linha e a execução fica vermelha todo dia |
| Yahoo (yfinance) | 429 / "Too Many Requests" em IPs de datacenter é comum | 4 tentativas com backoff (o `curl_cffi` imita um navegador). VIX, Brent, 10 anos, DXY, EWZ e Ibovespa vêm daqui: com bloqueio de mais de 10 dias, as features ficam NULL, a linha deixa de ser `is_complete` e o `ml.daily` falha |
| GDELT | 429 em 70–80% das requisições em qualquer IP | prazo de 8 min; throttling e prazo esgotado são aviso, e o dia seguinte relê pelo `news_fetch_log` |
| Google News RSS | sem bloqueio observado; captcha em HTML possível | a resposta fica no bronze; falha = aviso (passo opcional) |

**Plano de teste do WAF do BCB** (só dá para testar depois do push): na 1ª execução com `skip_publish=true`, procure no log do passo "Ingest core sources" por `SGS series ... FAILED`, "200 sem JSON" ou `text/html`, e abra os JSON de `data/bronze/bcb_sgs/` no artefato `debug`. Se as 8 séries falharem em execuções de dias diferentes, o bloqueio é do IP do runner, e as saídas grátis são: rodar a ingestão do BCB num self-hosted runner na máquina do dono (grátis, mas depende do PC ligado) ou passar por um proxy grátis (frágil).

### Outros cuidados

- **Crons desligados por inatividade**: em repositório público, o GitHub desliga os workflows agendados depois de 60 dias sem atividade no repositório. O push diário na branch `data` pode não contar. O `.github/workflows/keepalive.yml` roda no dia 1 de cada mês (e por `workflow_dispatch`) e chama `gh api -X PUT repos/$GITHUB_REPOSITORY/actions/workflows/daily.yml/enable`, com `actions: write` só nesse job. **Não foi verificado** se isso zera o contador de inatividade, nem se o próprio keepalive escapa do desligamento. Se a rotina parar, reative em Actions → daily → Enable workflow.
- **Release pública com dados de terceiros**: o `radar_state.tar.gz` é público (repositório público) e contém o banco inteiro, incluindo títulos e links de notícias de terceiros (Google News, GDELT) e os rótulos do LLM. Não tem segredo nenhum (o `.env` nunca entra), mas qualquer pessoa pode baixar. O GDELT pede citação ("Dados de notícias: The GDELT Project").
- **Releases imutáveis**: se a opção "immutable releases" for ligada no repositório, o `--clobber` deixa de funcionar e a publicação do estado falha.
- **Banco crescendo**: na simulação, o 1º `dbt build` levou o arquivo de 164,6 para 181,2 MB, e dois builds seguintes não mudaram nada (o DuckDB reaproveita os blocos livres depois do `CHECKPOINT`). O `state_manifest.json` registra o tamanho a cada execução. Se ele crescer demais, um `COPY FROM DATABASE` para um arquivo novo compacta o banco (teste de 27/11: 164,6 → 143,7 MB, 41 MB compactado).
