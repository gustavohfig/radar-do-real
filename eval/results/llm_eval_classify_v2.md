# Avaliação do LLM — classify_v2

- Modelo: `gemini-3.5-flash-lite` (gemini), prompt `classify_v2` sha `96311351b081`, lotes de 25
- Gerado em 2026-11-28T23:50:03+00:00 | golden set: 77 itens, avaliados: 77
- Execução: chamadas {'gemini': 4}, cache hits 0, tokens 20231, ids reenviados 0, parada: None

## Resumo

| campo | n | acurácia | F1 macro |
|---|---|---|---|
| direction_brl (só relevantes: gabarito média/alta) | 56 | 83.9% | 80.3% |
| direction_brl (todos) | 77 | 84.4% | 84.5% |
| topic | 77 | 89.6% | 88.5% |
| relevance_bin | 77 | 72.7% | 74.3% |
| horizon (só onde o gabarito tem valor) | 56 | 89.3% | 87.7% |

- Ruído detectado (gabarito baixa → LLM relevância < 0,3): 81.0%
- `numbers_grounded` verdadeiro: 100.0%

## direction_brl (só relevantes: gabarito média/alta)

| gabarito \ LLM | fortalece_real | enfraquece_real | neutro |
|---|---|---|---|
| **fortalece_real** | 14 | 0 | 0 |
| **enfraquece_real** | 0 | 26 | 2 |
| **neutro** | 3 | 4 | 7 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| fortalece_real | 82.4% | 100.0% | 90.3% | 14 |
| enfraquece_real | 86.7% | 92.9% | 89.7% | 28 |
| neutro | 77.8% | 50.0% | 60.9% | 14 |

## direction_brl (todos)

| gabarito \ LLM | fortalece_real | enfraquece_real | neutro |
|---|---|---|---|
| **fortalece_real** | 14 | 0 | 0 |
| **enfraquece_real** | 0 | 26 | 2 |
| **neutro** | 5 | 5 | 25 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| fortalece_real | 73.7% | 100.0% | 84.8% | 14 |
| enfraquece_real | 83.9% | 92.9% | 88.1% | 28 |
| neutro | 92.6% | 71.4% | 80.6% | 35 |

## topic

| gabarito \ LLM | politica_monetaria_br | fiscal_br | politica_br | fed_eua | macro_global | commodities | fluxo_cambial | outro |
|---|---|---|---|---|---|---|---|---|
| **politica_monetaria_br** | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **fiscal_br** | 1 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| **politica_br** | 0 | 1 | 9 | 0 | 0 | 0 | 0 | 0 |
| **fed_eua** | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| **macro_global** | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| **commodities** | 0 | 0 | 0 | 1 | 1 | 6 | 1 | 1 |
| **fluxo_cambial** | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| **outro** | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 15 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| politica_monetaria_br | 71.4% | 100.0% | 83.3% | 5 |
| fiscal_br | 92.3% | 92.3% | 92.3% | 13 |
| politica_br | 100.0% | 90.0% | 94.7% | 10 |
| fed_eua | 90.9% | 100.0% | 95.2% | 10 |
| macro_global | 71.4% | 100.0% | 83.3% | 5 |
| commodities | 100.0% | 60.0% | 75.0% | 10 |
| fluxo_cambial | 87.5% | 100.0% | 93.3% | 7 |
| outro | 93.8% | 88.2% | 90.9% | 17 |

## relevance_bin

| gabarito \ LLM | baixa | media | alta |
|---|---|---|---|
| **baixa** | 17 | 4 | 0 |
| **media** | 1 | 18 | 3 |
| **alta** | 0 | 13 | 21 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| baixa | 94.4% | 81.0% | 87.2% | 21 |
| media | 51.4% | 81.8% | 63.2% | 22 |
| alta | 87.5% | 61.8% | 72.4% | 34 |

## horizon (só onde o gabarito tem valor)

| gabarito \ LLM | curto | medio |
|---|---|---|
| **curto** | 35 | 2 |
| **medio** | 4 | 15 |

| classe | precisão | recall | F1 | suporte |
|---|---|---|---|---|
| curto | 89.7% | 94.6% | 92.1% | 37 |
| medio | 88.2% | 78.9% | 83.3% | 19 |

## Calibração de `confidence` (direção, itens relevantes)

| faixa | n | confiança média | acurácia |
|---|---|---|---|
| [0.00, 0.50) | 0 | — | — |
| [0.50, 0.70) | 24 | 59.8% | 79.2% |
| [0.70, 0.85) | 27 | 74.3% | 85.2% |
| [0.85, 1.00] | 5 | 86.0% | 100.0% |

## Divergências de direção nos relevantes (9)

| título | gabarito | LLM (conf.) | justificativa do LLM |
|---|---|---|---|
| Inflação de setembro fura teto da meta e divide o mercado sobre os rumos da Selic | neutro | fortalece_real (0.65) | Inflação acima da meta pressiona o BC a elevar a Selic, o que tende a beneficiar o real. |
| Dólar fecha a R$5,82 com foco em medidas fiscais | neutro | fortalece_real (0.70) | Fechamento do dólar a R$ 5,82 impulsionado pelo foco em medidas fiscais. |
| Ibovespa e dólar avançam com foco em cenário eleitoral e petróleo | enfraquece_real | neutro (0.50) | Foco no cenário eleitoral e no petróleo relata movimentos do mercado sem direção unívoca clara. |
| Pres. Donald Trump establishes committee to investigate Federal Reserve’s Lisa Cook in lat | neutro | enfraquece_real (0.55) | A atrito político envolvendo dirigente do Fed gera incerteza institucional nos EUA, com reflexos globais. |
| AIE prevê excesso de oferta de petróleo no quarto trimestre deste ano | neutro | enfraquece_real (0.60) | Excesso de oferta de petróleo tende a derrubar os preços da commodity, o que pesa sobre termos de troca do Brasil. |
| Dólar em alta, minério e petróleo em queda: o real pode perder mais força? | enfraquece_real | neutro (0.50) | Manchete no formato de análise questionando a perda de força do real com base em quedas de minério e petróleo. |
| Dólar dispara e fecha no maior patamar em mais de 1 ano | neutro | enfraquece_real (0.70) | Relata disparo do dólar e fechamento no maior patamar em mais de 1 ano, sem especificar um gatilho único no título. |
| Dólar sobe 1,08% e atinge R$ 5,231 nesta quinta | neutro | enfraquece_real (0.70) | Relata alta de 1,08% do dólar a R$ 5,231 sem citar o motivo determinante. |
| Cotação do dólar: PTAX registra R$ 4,9892; mercado doméstico fecha o fim de semana com rea | neutro | fortalece_real (0.70) | Relata PTAX a R$ 4,9892 e fechamento com fortalecimento do real. |
