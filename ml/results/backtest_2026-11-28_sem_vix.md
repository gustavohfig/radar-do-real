# Backtest walk-forward — 2026-11-28_sem_vix

- Extrato: `features_daily_20261128.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `cfd3815ab966`), extraído em 2026-11-28T02:46:13+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `vix`, `vix_*`
- 33 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dff`, `dgs2`, `dgs10`, `us_slope_10y_2y`, `diff_selic_dff`, `diff_cdi_dff`, `diff_selic_dgs2`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `brent_ret_1d`, `brent_ret_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_fx_month_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 360 s.

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 17, 4/400 → 11, 8/100 → 25, 8/400 → 7; rodadas min/mediana/máx = 10/60/235. Logística, C escolhido: {1e-05: 21, 0.001: 21, 0.0001: 12, 0.01: 6}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.501 [0.486; 0.518] | 0.503 [0.488; 0.520] | 0.505 [0.488; 0.523] | 0.2507 [0.2498; 0.2515] | 0.6945 [0.6927; 0.6961] |
| LightGBM | 0.512 [0.496; 0.529] | 0.514 [0.497; 0.530] | 0.516 [0.496; 0.534] | 0.2503 [0.2490; 0.2515] | 0.6937 [0.6912; 0.6962] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.69369 | -0.00054 [-0.00304; +0.00212] | 0.642 | -0.43 | 0.667 |
| log_loss | (a) taxa base | 0.69374 | 0.69369 | +0.00006 [-0.00240; +0.00275] | 0.477 | +0.05 | 0.481 |
| log_loss | (d) logística | 0.69447 | 0.69369 | +0.00079 [-0.00154; +0.00309] | 0.254 | +0.73 | 0.233 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25027 | -0.00027 [-0.00150; +0.00105] | 0.641 | -0.43 | 0.666 |
| brier | (a) taxa base | 0.25030 | 0.25027 | +0.00003 [-0.00119; +0.00137] | 0.475 | +0.05 | 0.479 |
| brier | (d) logística | 0.25066 | 0.25027 | +0.00039 [-0.00077; +0.00153] | 0.253 | +0.73 | 0.233 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00054, IC95 [-0.00304; +0.00212], DM p=0.667); por Brier = (b) random walk (diferença -0.00027, IC95 [-0.00150; +0.00105], DM p=0.666).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | -1.2% | -2.1% | -2.7% | -0.15 [-0.68; 0.39] | 29.0 | 40.2% |
| LightGBM | 5.5% | 2.2% | 0.1% | 0.16 [-0.32; 0.63] | 108.8 | 43.0% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.493 [0.477; 0.510] | 0.492 [0.477; 0.508] | 0.475 [0.457; 0.492] | 0.2513 [0.2506; 0.2521] | 0.6958 [0.6943; 0.6974] |
| LightGBM | 0.501 [0.484; 0.517] | 0.499 [0.482; 0.515] | 0.496 [0.478; 0.514] | 0.2514 [0.2504; 0.2524] | 0.6960 [0.6940; 0.6981] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00283, IC95 [-0.00490; -0.00083], DM p=0.997); por Brier = (b) random walk (diferença -0.00139, IC95 [-0.00242; -0.00039], DM p=0.997).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.414 | 0.6938 | 0.546 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.428 | 0.6968 | 0.556 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6946 | 0.505 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.518 | 0.6897 | 0.522 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.479 | 0.6938 | 0.532 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.525 | 0.6927 | 0.528 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.46 | 0.52 | 0.48 | 0.41 | 0.48 | 0.46 | 0.46 | 0.47 | 0.43 | 0.52 | 0.44 | 0.49 | 0.50 | 0.45 | 0.46 |
| LightGBM | 0.48 | 0.53 | 0.49 | 0.52 | 0.52 | 0.41 | 0.49 | 0.53 | 0.48 | 0.50 | 0.49 | 0.59 | 0.49 | 0.53 | 0.52 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.481 [0.463; 0.503] | 0.6953 |
| LightGBM | 0.485 [0.464; 0.504] | 0.7050 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 9.1% | +0.00049 | +0.0020 |
| `fx_dist_ma21` | 7.9% | -0.00031 | -0.0031 |
| `fx_dist_ma63` | 7.2% | +0.00001 | +0.0018 |
| `brent_ret_5d` | 7.0% | +0.00016 | +0.0004 |
| `fx_vol_21d` | 5.4% | +0.00027 | +0.0030 |
| `real_rate_exante` | 5.2% | -0.00001 | -0.0002 |
| `brent_ret_1d` | 4.7% | +0.00028 | -0.0002 |
| `focus_fx_eoy_gap` | 4.3% | -0.00006 | +0.0002 |
| `ewz_ret_1d` | 4.2% | +0.00017 | +0.0007 |
| `focus_ipca_eoy_median` | 3.9% | -0.00008 | -0.0007 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00049), `ewz_ret_5d` (+0.00031), `brent_ret_1d` (+0.00028), `fx_vol_21d` (+0.00027), `dxy_ice_ret_1d` (+0.00027).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00894 | 0.00640 | -0.0124 [-0.0245; -0.0003] | 0.504 |
| LightGBM (l2) | 0.00889 | 0.00636 | -0.0015 [-0.0112; 0.0076] | 0.515 |

Tempo do horizonte: 188 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 14, 4/400 → 25, 8/100 → 17, 8/400 → 4; rodadas min/mediana/máx = 10/30/252. Logística, C escolhido: {1e-05: 25, 0.001: 14, 0.0001: 10, 0.01: 6, 0.1: 3, 1.0: 2}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.515 [0.487; 0.545] | 0.505 [0.478; 0.530] | 0.490 [0.455; 0.523] | 0.2541 [0.2503; 0.2578] | 0.7019 [0.6939; 0.7096] |
| LightGBM | 0.500 [0.470; 0.529] | 0.493 [0.466; 0.521] | 0.475 [0.442; 0.506] | 0.2542 [0.2510; 0.2573] | 0.7018 [0.6953; 0.7081] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70176 | -0.00862 [-0.01536; -0.00228] | 0.995 | -2.93 | 0.998 |
| log_loss | (a) taxa base | 0.69522 | 0.70176 | -0.00655 [-0.01309; -0.00034] | 0.980 | -2.23 | 0.987 |
| log_loss | (d) logística | 0.70188 | 0.70176 | +0.00012 [-0.00544; +0.00540] | 0.485 | +0.04 | 0.482 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25419 | -0.00419 [-0.00749; -0.00106] | 0.995 | -2.90 | 0.998 |
| brier | (a) taxa base | 0.25103 | 0.25419 | -0.00315 [-0.00634; -0.00012] | 0.980 | -2.18 | 0.985 |
| brier | (d) logística | 0.25414 | 0.25419 | -0.00005 [-0.00269; +0.00244] | 0.511 | -0.04 | 0.514 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00862, IC95 [-0.01536; -0.00228], DM p=0.998); por Brier = (b) random walk (diferença -0.00419, IC95 [-0.00749; -0.00106], DM p=0.998).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 3.0% | 2.8% | 2.6% | 0.20 [-0.32; 0.71] | 6.2 | 66.2% |
| LightGBM | -0.7% | -1.1% | -1.4% | -0.08 [-0.63; 0.47] | 13.2 | 59.9% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.510 [0.481; 0.542] | 0.492 [0.466; 0.518] | 0.472 [0.437; 0.508] | 0.2533 [0.2498; 0.2569] | 0.7001 [0.6928; 0.7074] |
| LightGBM | 0.512 [0.485; 0.539] | 0.495 [0.473; 0.518] | 0.479 [0.445; 0.512] | 0.2539 [0.2505; 0.2574] | 0.7011 [0.6943; 0.7082] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00798, IC95 [-0.01549; -0.00092], DM p=0.990); por Brier = (b) random walk (diferença -0.00387, IC95 [-0.00758; -0.00036], DM p=0.989).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.400 | 0.7233 | 0.590 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.319 | 0.7085 | 0.612 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.465 | 0.7038 | 0.493 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.346 | 0.7016 | 0.594 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.344 | 0.6944 | 0.596 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.432 | 0.7054 | 0.473 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.30 | 0.44 | 0.64 | 0.40 | 0.48 | 0.52 | 0.40 | 0.44 | 0.32 | 0.35 | 0.38 | 0.49 | 0.45 | 0.39 | 0.39 |
| LightGBM | 0.33 | 0.43 | 0.53 | 0.35 | 0.46 | 0.42 | 0.40 | 0.45 | 0.34 | 0.53 | 0.42 | 0.43 | 0.49 | 0.35 | 0.39 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.498 [0.464; 0.534] | 0.6936 |
| LightGBM | 0.520 [0.490; 0.550] | 0.6969 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `real_rate_exante` | 13.6% | +0.00043 | +0.0017 |
| `us_slope_10y_2y` | 9.3% | +0.00004 | +0.0004 |
| `focus_fx_eoy_gap` | 7.5% | -0.00155 | -0.0106 |
| `dgs10` | 7.4% | -0.00019 | -0.0022 |
| `focus_ipca_eoy_median` | 7.3% | -0.00034 | -0.0019 |
| `ipca_12m_pct` | 6.6% | -0.00147 | -0.0086 |
| `selic_eff_aa` | 4.4% | -0.00012 | -0.0002 |
| `dgs2` | 4.2% | +0.00006 | +0.0003 |
| `fx_vol_21d` | 3.8% | +0.00038 | +0.0016 |
| `diff_selic_dgs2` | 3.7% | -0.00032 | -0.0026 |

Top 5 por permutação (Δ log loss): `real_rate_exante` (+0.00043), `fx_vol_21d` (+0.00038), `ewz_ret_5d` (+0.00034), `focus_fx_month_gap` (+0.00033), `fx_ret_5d` (+0.00027).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02082 | 0.01562 | -0.0589 [-0.1076; -0.0144] | 0.501 |
| LightGBM (l2) | 0.02041 | 0.01533 | -0.0179 [-0.0472; 0.0086] | 0.509 |

Tempo do horizonte: 171 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.516 [0.496; 0.534]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00054, IC95 [-0.00304; +0.00212], DM p=0.667); por Brier = (b) random walk (diferença -0.00027, IC95 [-0.00150; +0.00105], DM p=0.666))
- **h=5:** LightGBM com AUC 0.475 [0.442; 0.506]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00862, IC95 [-0.01536; -0.00228], DM p=0.998); por Brier = (b) random walk (diferença -0.00419, IC95 [-0.00749; -0.00106], DM p=0.998))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
