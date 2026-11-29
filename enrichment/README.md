# enrichment — classificação de notícias e explicação diária (LLM)

- `classify_news.py`: classifica as manchetes de `bronze.news` com o Gemini (`gemini-3.5-flash-lite`, free tier) e
  grava em `enrichment.news_labels` (chave `news_id` + `prompt_version`). O prompt padrão é `classify_v1`
  (`config.py`, variável `LLM_PROMPT_VERSION`).
- `explain.py`: explicação diária da previsão, ancorada nas features e nas notícias rotuladas.
- Cache das respostas e log de chamadas em `data/llm_cache/llm_cache.sqlite` (fora do DuckDB).
- A qualidade do classificador é medida em `eval/` (golden set de 77 manchetes, `eval/README.md`).

## Avaliação classify_v1 vs classify_v2

Avaliado em 28/11/2026 com o script de sempre (`eval/evaluate_llm.py`), no mesmo golden set (77 itens), mesmo modelo
(`gemini-3.5-flash-lite`) e lotes de 25. O v1 não foi refeito: vale o JSON da execução original (4 chamadas, na época). O v2 custou 4 chamadas novas:

```bash
LLM_PROMPT_VERSION=classify_v2 .venv/Scripts/python.exe eval/evaluate_llm.py --max-calls 6
```

Relatórios completos: `eval/results/llm_eval_classify_v1.md` e `eval/results/llm_eval_classify_v2.md`. Os testes
pareados (bootstrap de 5.000 reamostragens dos 77 itens e McNemar exato) foram calculados sobre esses dois JSONs.

| campo | n | v1 acurácia | v2 acurácia | v1 F1 macro | v2 F1 macro | Δ F1 macro, IC 95% (bootstrap pareado) | McNemar (só v1 certo / só v2 certo, p) |
|---|---|---|---|---|---|---|---|
| direção (relevantes) | 56 | 76,8% | **83,9%** | 67,1% | **80,3%** | +13,2 p.p. [+1,7; +25,4] | 1 / 5, p = 0,22 |
| direção (todos) | 77 | 80,5% | 84,4% | 79,7% | 84,5% | +4,8 p.p. [−1,4; +12,1] | 2 / 5, p = 0,45 |
| tema | 77 | **93,5%** | 89,6% | **92,1%** | 88,5% | −3,6 p.p. [−13,0; +6,0] | 6 / 3, p = 0,51 |
| relevância (faixa) | 77 | **76,6%** | 72,7% | 75,4% | 74,3% | −1,1 p.p. [−10,6; +8,5] | 10 / 7, p = 0,63 |
| horizonte | 56 | 82,1% | **89,3%** | 53,4% | 87,7% | — | — |

Por classe (F1, v1 → v2):

- Direção nos relevantes: `fortalece_real` 77,8% → 90,3% (14), `enfraquece_real` 88,1% → 89,7% (28),
  `neutro` 35,3% → 60,9% (14; o recall subiu de 21% para 50%). Nenhuma classe de direção piorou.
- Tema: `commodities` caiu de 100% para 75% (10; 4 erros novos, como "Minério de ferro sobe 1% com aposta em alta
  menor do Fed" → `fed_eua`), e `fiscal_br` caiu de 100% para 92,3% (13). As outras ficaram iguais ou com ±1 item.
- Relevância: `alta` caiu de 81,1% para 72,4% (34; o recall foi de 88% para 62%). O v2 dá 0,6 a manchetes que o v1
  punha em 0,7–0,8 (DXY, decisão do Fed, "dólar sobe com cautela eleitoral"), provavelmente puxado pelos valores dos
  exemplos fixos (0,4 a 0,7). `media` subiu de 55,0% para 63,2% (22) e `baixa` foi de 90,0% para 87,2% (21; o ruído
  detectado caiu de 85,7% para 81,0%).
- `numbers_grounded`: 100% nos dois.

Comportamento específico do v2:

- **Convenção de sinal**: o v1 errou 2 manchetes com o sinal trocado ("Após duas sessões em queda, dólar volta a subir
  com alta do petróleo" e "Ibovespa e dólar avançam com foco em cenário eleitoral e petróleo" → `fortalece_real`).
  O v2 não errou nenhuma (0 inversões fortalece ↔ enfraquece). Os 8 itens em que v1 e v2 discordam são quase todos
  petróleo e opinião que o v1 forçava para uma direção e o v2 deixa em `neutro`.
- **`is_market_recap`**: verdadeiro em 22 dos 77. Todas as manchetes com cara de relato ("dólar sobe/cai/fecha…") foram
  marcadas. Algumas marcações discutíveis: "O dólar supera o Bitcoin…", "US Dollar Index (DXY) rises above 103.00…".
  O golden set não tem esse campo, então a precisão não foi medida.
- **Relato sem motivo continua errado**: "Dólar sobe 1,08% e atinge R$ 5,231 nesta quinta" e "Dólar dispara e fecha
  no maior patamar em mais de 1 ano" saem `enfraquece_real` (gabarito `neutro`) nas duas versões, com
  `is_market_recap = true`. O modelo marca o relato mas não aplica a regra de neutro.
- **Calibração**: a faixa de confiança 0,5–0,7 acerta 40% no v1 e 79% no v2. Os cortes de 0,7 usados em `explain.py`
  e `ml/news.py` foram escolhidos com o v1 e não valem para o v2. Com o filtro do `explain` (confiança e relevância
  ≥ 0,7), o v1 deixa passar 37 dos 77 itens (94,6% de direção certa) e o v2 só 23 (100%).
- Custo: 4 chamadas nas duas versões. Tokens: 14.342 no v1 (6.945 de entrada) e 20.231 no v2 (11.620 de entrada).
  O prompt maior, com os exemplos, custa cerca de 41% a mais por lote. Ainda cabe no free tier.

### Decisão: o padrão continua `classify_v1`

O critério era trocar só se o v2 fosse melhor no F1 macro além do ruído e não fosse pior em nenhuma classe com
suporte razoável. O v2 passa na primeira parte, só para a direção nos relevantes: o IC do Δ F1 exclui o zero, mas a
diferença de acurácia (5 contra 1 pares discordantes) não é significativa no McNemar. Ele não passa na segunda
parte: piora `relevância = alta` (34 itens) e o tema `commodities` (10 itens). E a relevância é usada no pipeline:
`explain.py` filtra relevância ≥ 0,7 e `ml/news.py` ≥ 0,5.

Limites desta avaliação, que reforçam manter o v1:

- O gabarito tem um único rotulador, que também é um LLM (ver `eval/README.md`), e só 77 itens.
- O v2 foi escrito depois de ver os erros do v1 neste mesmo golden set. Nenhuma manchete do golden set está no
  prompt (nenhum trecho em comum de 30+ caracteres), mas o ganho tende a ser otimista.
- O critério é assimétrico: a melhora foi testada contra o ruído, mas as pioras (`alta`, `commodities`) entram pela
  estimativa pontual e também estão dentro do ruído (tema: IC do Δ [−13,0; +6,0], p = 0,51).

Além disso, trocar o padrão hoje quebraria o pipeline diário sem aviso:

1. **Cache**: a chave é `sha256(texto | modelo | prompt_version | prompt_sha)`. O v2 não reaproveita nada do cache do
   v1, e toda a base de notícias teria de ser classificada de novo, em lotes de 25, dentro do orçamento diário de 200
   chamadas.
2. **Rótulos antigos**: `enrichment.news_labels` tem chave `news_id + prompt_version`. Os rótulos v1 ficam como estão.
   `classify_news` só pula notícias já rotuladas com a versão ativa, então a partir da troca as notícias novas
   ganhariam só rótulos v2.
3. **Leitores fixos no v1**: `explain.load_available_news` (`prompt_version="classify_v1"`, sem ler o `Settings`) e
   `ml.news.load_labelled_news` (mesmo padrão) continuariam lendo só v1. A explicação diária ficaria sem notícias
   novas, sem erro e sem aviso. `app/export.py` pega o rótulo mais recente de qualquer versão e misturaria as duas.
   O placar do painel aponta para `llm_eval_classify_v1.json` (`DEFAULT_EVAL`).
4. Os cortes de confiança 0,7 teriam de ser recalibrados (ver calibração acima).

### Próximo passo sugerido (classify_v3)

Manter as regras de direção do v2 (convenção de sinal, critério de neutro) e tirar dele as âncoras de relevância:
exemplos com 0,8–0,9 para Fed, DXY e "dólar sobe com motivo", e a escala de relevância do v1. Reforçar que relato sem
motivo é `neutro` mesmo com `is_market_recap = true`, e voltar `commodities` como tema quando a commodity é o sujeito
da manchete. Antes de trocar o padrão:

- fazer `explain.py` e `ml/news.py` lerem `Settings().prompt_version`;
- recalibrar os cortes de confiança no eval;
- planejar o backfill dos rótulos.

Para separar uma diferença de 5 p.p. do ruído, o golden set precisa de mais itens, sobretudo `neutro` e
`commodities`.
