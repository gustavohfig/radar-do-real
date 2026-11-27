# Avaliação do classificador de notícias (LLM)

Aqui fica o gabarito (`golden_set.csv`), o script que mede o LLM contra ele (`evaluate_llm.py`) e os resultados
(`results/llm_eval_<prompt_version>.md` e `.json`).

```bash
.venv/Scripts/python.exe eval/evaluate_llm.py --dry-run   # quantas requisições seriam feitas (nenhuma chamada)
.venv/Scripts/python.exe eval/evaluate_llm.py             # roda (cerca de 4 requisições; depois sai do cache)
```

O script usa o classificador de produção (`enrichment`), só com o Gemini (sem fallback para o Ollama, para medir um
modelo só) e o mesmo cache de respostas: rodar de novo com o mesmo modelo e o mesmo prompt não faz chamadas. Ele
**não grava** em `enrichment.news_labels`. Para um prompt novo, aponte `LLM_PROMPT_VERSION=classify_v2` e rode de
novo; o relatório sai com outro nome e dá para comparar as versões.

## O gabarito

77 notícias reais de `bronze.news` (Google News, set–nov/2026), escolhidas por tema com consultas por palavra-chave e
completadas com uma amostra aleatória. O conjunto inclui de propósito:

- ruído: homônimos de "Powell" (NBA, ator, obituários), "real" no sentido de "reajuste real", stablecoin "Brazilian
  Real", campanha local chamada "Copom", política de Portugal, cotações do Paquistão;
- manchetes que só relatam o movimento ("Dólar sobe 1,08% e atinge R$ 5,231") e manchetes com o motivo citado
  ("Dólar sobe ... com inflação dos EUA").

Nenhuma notícia tem descrição: o Google News RSS só traz o título, então o LLM e o gabarito veem o mesmo texto.

Colunas: `news_id, title, description, published_at_utc, relevance_bin, direction_brl, topic, horizon, notes`.
Os rótulos foram dados **antes** de olhar `enrichment.news_labels` ou o cache, só com o título.

## Critério de rotulagem

**Relevância** (`relevance_bin`, comparada com `relevance` do LLM nos cortes 0,3 e 0,6):

- `alta` (> 0,6): canal direto e forte para o USD/BRL. Decisão ou sinal do Copom/Fed, dado ou votação fiscal,
  intervenção do BC no câmbio, fluxo cambial, pesquisa eleitoral com reação de mercado, DXY, e manchetes do câmbio que
  citam o motivo.
- `media` (0,3–0,6): canal indireto ou fraco. Opiniões e editoriais, projeções (Focus, bancos), commodities sem efeito
  claro, geopolítica sem direção, manchetes que só relatam o movimento do dólar.
- `baixa` (< 0,3): sem canal macro para o câmbio (ruído, finanças pessoais, outros países sem ligação, notícias de
  empresas pequenas). Nesse caso a direção é sempre `neutro` e o horizonte fica vazio.

**Direção** (`direction_brl`), sempre sobre o **real**:

- `fortalece_real`: juros brasileiros mais altos ou BC mais cauteloso nos cortes (carry), notícia fiscal boa (ajuste
  aprovado, compromisso fiscal), intervenção do BC vendendo dólar ou swap, resultado eleitoral recebido bem pelo
  mercado, dólar global fraco, Fed mais brando, alta de minério.
- `enfraquece_real`: risco ou dado fiscal ruim, ruído político e incerteza na equipe econômica, pesquisa eleitoral
  que o mercado leu mal, ata do Copom mais branda, Fed mais duro, inflação dos EUA alta, DXY forte, aversão a risco,
  fluxo cambial negativo, queda de commodities exportadas, e "dólar sobe mesmo com intervenção".
- `neutro`: efeito ambíguo (petróleo é o caso típico: o Brasil exporta, mas alta forte do petróleo vem junto com
  inflação e aversão a risco), opinião sem decisão, notícia irrelevante, e manchete que **só relata** o movimento do
  dólar sem motivo. Este último segue a regra do prompt v1: a manchete descreve o passado e não diz por quê.
- Se a manchete traz o motivo, a direção segue o motivo ("dólar sobe com cautela eleitoral" → `enfraquece_real`).

**Tema** (`topic`): o assunto que move o câmbio na notícia, com as definições do prompt. Quando há dois, vale o citado
como causa (ex.: "dólar sobe com inflação dos EUA" → `fed_eua`). Ruído e manchetes que só relatam o câmbio ficam em
`outro`, porque nenhum tema se aplica. Notícia de outro país sem canal para o Brasil fica em `outro`, ou em
`macro_global`/`commodities` quando o assunto é esse.

**Horizonte** (`horizon`): `curto` para dados e movimentos do dia, decisões e pesquisas; `medio` para projeções,
política fiscal e mudanças de expectativa; vazio quando a relevância é baixa. Nenhum item ficou com `longo`, então
essa classe não é medida.

## Limitações

- **Um único rotulador, e ele também é um LLM** (o agente revisor, Claude). Não há segundo anotador nem medida de
  concordância (kappa). Parte do acerto ou do erro pode vir de vieses parecidos entre os dois modelos, e não de
  "verdade econômica". Os casos ambíguos estão marcados em `notes`.
- 77 itens: o intervalo de confiança de uma acurácia de 80% fica perto de ±9 p.p. Algumas classes têm 5 exemplos
  (`politica_monetaria_br`, `macro_global`), e o F1 delas varia muito com um acerto a mais ou a menos.
- O gabarito mede se o LLM segue o **critério**, não se a notícia de fato moveu o câmbio. A validação final é o
  ganho da feature contra o baseline na Fase 7.
- Só títulos (sem descrição) e só Google News de set–nov/2026, um período dominado por eleição, risco fiscal e Fed
  duro. O resultado pode mudar em outro regime.
- As notícias são de 2026 e o modelo pode ter visto o desfecho no treino. O prompt pede para não usar fatos
  posteriores, mas isso não elimina o risco de vazamento num backtest.
