# Avaliação do LLM — classify_v1

- Modelo: `gemini-3.5-flash-lite` (gemini), prompt `classify_v1` sha `babeef1bca0d`, lotes de 25
- Gerado em 2026-11-27T04:11:33+00:00 | golden set: 77 itens, avaliados: 77
- Execução: chamadas {'gemini': 4}, cache hits 1, tokens 14342, ids reenviados 0, parada: None

## Resumo

| campo | n | acurácia | F1 macro |
|---|---|---|---|
| direction_brl (só relevantes: gabarito média/alta) | 56 | 76.8% | 67.1% |
| direction_brl (todos) | 77 | 80.5% | 79.7% |
| topic | 77 | 93.5% | 92.1% |
| relevance_bin | 77 | 76.6% | 75.4% |
| horizon (só onde o gabarito tem valor) | 56 | 82.1% | 53.4% |

- Ruído detectado (gabarito baixa → LLM relevância < 0,3): 85.7%
- `numbers_grounded` verdadeiro: 100.0%

## direction_brl (só relevantes: gabarito média/alta)

| gabarito \ LLM | fortalece_real | enfraquece_real | neutro |
|---|---|---|---|
| **fortalece_real** | 14 | 0 | 0 |
| **enfraquece_real** | 2 | 26 | 0 |
| **neutro** | 6 | 5 | 3 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| fortalece_real | 63.6% | 100.0% | 77.8% | 14 |
| enfraquece_real | 83.9% | 92.9% | 88.1% | 28 |
| neutro | 100.0% | 21.4% | 35.3% | 14 |

## direction_brl (todos)

| gabarito \ LLM | fortalece_real | enfraquece_real | neutro |
|---|---|---|---|
| **fortalece_real** | 14 | 0 | 0 |
| **enfraquece_real** | 2 | 26 | 0 |
| **neutro** | 8 | 5 | 22 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| fortalece_real | 58.3% | 100.0% | 73.7% | 14 |
| enfraquece_real | 83.9% | 92.9% | 88.1% | 28 |
| neutro | 100.0% | 62.9% | 77.2% | 35 |

## topic

| gabarito \ LLM | politica_monetaria_br | fiscal_br | politica_br | fed_eua | macro_global | commodities | fluxo_cambial | outro |
|---|---|---|---|---|---|---|---|---|
| **politica_monetaria_br** | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| **fiscal_br** | 0 | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| **politica_br** | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| **fed_eua** | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| **macro_global** | 0 | 0 | 0 | 1 | 4 | 0 | 0 | 0 |
| **commodities** | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 |
| **fluxo_cambial** | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| **outro** | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 14 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| politica_monetaria_br | 80.0% | 80.0% | 80.0% | 5 |
| fiscal_br | 100.0% | 100.0% | 100.0% | 13 |
| politica_br | 83.3% | 100.0% | 90.9% | 10 |
| fed_eua | 90.9% | 100.0% | 95.2% | 10 |
| macro_global | 80.0% | 80.0% | 80.0% | 5 |
| commodities | 100.0% | 100.0% | 100.0% | 10 |
| fluxo_cambial | 100.0% | 100.0% | 100.0% | 7 |
| outro | 100.0% | 82.4% | 90.3% | 17 |

## relevance_bin

| gabarito \ LLM | baixa | media | alta |
|---|---|---|---|
| **baixa** | 18 | 3 | 0 |
| **media** | 1 | 11 | 10 |
| **alta** | 0 | 4 | 30 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| baixa | 94.7% | 85.7% | 90.0% | 21 |
| media | 61.1% | 50.0% | 55.0% | 22 |
| alta | 75.0% | 88.2% | 81.1% | 34 |

## horizon (só onde o gabarito tem valor)

| gabarito \ LLM | curto | medio | none |
|---|---|---|---|
| **curto** | 33 | 4 | 0 |
| **medio** | 5 | 13 | 1 |
| **none** | 0 | 0 | 0 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| curto | 86.8% | 89.2% | 88.0% | 37 |
| medio | 76.5% | 68.4% | 72.2% | 19 |
| none | 0.0% | 0.0% | 0.0% | 0 |

## Calibração de `confidence` (direção, itens relevantes)

| faixa | n | confiança média | acurácia |
|---|---|---|---|
| [0.00, 0.50) | 0 | — | — |
| [0.50, 0.70) | 15 | 58.0% | 40.0% |
| [0.70, 0.85) | 35 | 74.3% | 88.6% |
| [0.85, 1.00] | 6 | 90.0% | 100.0% |

## Divergências de direção nos relevantes (13)

| título | gabarito | LLM (conf.) | justificativa do LLM |
|---|---|---|---|
| Dívida pública em reais não garante juros menores para o Brasil, diz Galípolo | neutro | enfraquece_real (0.70) | Declaração de Galípolo sobre dívida pública em reais e juros reforça preocupações fiscais, pesando sobre o real. |
| Inflação de setembro fura teto da meta e divide o mercado sobre os rumos da Selic | neutro | fortalece_real (0.60) | Inflação acima da meta divide o mercado e pode forçar juros mais altos, o que tende a atrair capital para o real. |
| Dólar fecha a R$5,82 com foco em medidas fiscais | neutro | fortalece_real (0.80) | Fechamento do dólar a R$5,82 guiado pelo foco positivo em medidas fiscais. |
| Ibovespa e dólar avançam com foco em cenário eleitoral e petróleo | enfraquece_real | fortalece_real (0.70) | Avanço do mercado com foco em cenário eleitoral. |
| Pres. Donald Trump establishes committee to investigate Federal Reserve’s Lisa Cook in lat | neutro | enfraquece_real (0.60) | Atrito político envolvendo o Federal Reserve. |
| Petróleo opera abaixo de US$ 100 após revés de Trump elevar apostas no fim da guerra com I | neutro | fortalece_real (0.60) | Queda do petróleo abaixo de US$ 100 com recuo de tensões geopolíticas. |
| Guerra nuclear, petróleo, ONU e mais: veja ponto a ponto do que foi definido em reunião en | neutro | fortalece_real (0.50) | Reunião de cúpula global sobre geopolítica e petróleo. |
| Brent atinge US$ 117 o barril e caminha para 4º mês consecutivo de alta de dois dígitos | neutro | fortalece_real (0.70) | Brent atinge US$ 117 o barril, impulsionando receitas de exportação brasileira. |
| AIE prevê excesso de oferta de petróleo no quarto trimestre deste ano | neutro | enfraquece_real (0.60) | AIE prevê excesso de oferta de petróleo no quarto trimestre deste ano, pressionando preços. |
| Após duas sessões em queda, dólar volta a subir com alta do petróleo | enfraquece_real | fortalece_real (0.60) | Dólar volta a subir com alta do petróleo, efeito misto para o câmbio. |
| Dólar dispara e fecha no maior patamar em mais de 1 ano | neutro | enfraquece_real (0.60) | Notícia relata alta do dólar para o maior patamar em mais de 1 ano. |
| Dólar sobe 1,08% e atinge R$ 5,231 nesta quinta | neutro | enfraquece_real (0.60) | Dólar sobe 1,08% e atinge R$ 5,231 nesta quinta. |
| Cotação do dólar: PTAX registra R$ 4,9892; mercado doméstico fecha o fim de semana com rea | neutro | fortalece_real (0.60) | PTAX registra R$ 4,9892 com real mais forte no fechamento. |
