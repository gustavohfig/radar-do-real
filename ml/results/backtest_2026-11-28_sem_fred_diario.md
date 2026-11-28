# Backtest walk-forward — 2026-11-28_sem_fred_diario

- Extrato: `features_daily_20261128.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `cfd3815ab966`), extraído em 2026-11-28T02:46:13+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `dff`, `dgs2`, `dgs10`, `vix`, `vix_*`, `us_slope_*`, `diff_*_dff`, `diff_*_dgs2`
- 26 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `brent_ret_1d`, `brent_ret_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_fx_month_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 305 s.

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 14, 4/400 → 16, 8/100 → 26, 8/400 → 4; rodadas min/mediana/máx = 10/73/197. Logística, C escolhido: {0.001: 27, 1e-05: 13, 0.0001: 9, 0.01: 6, 0.1: 4, 1.0: 1}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.512 [0.497; 0.527] | 0.514 [0.499; 0.529] | 0.518 [0.501; 0.536] | 0.2500 [0.2491; 0.2508] | 0.6931 [0.6914; 0.6948] |
| LightGBM | 0.510 [0.493; 0.526] | 0.511 [0.494; 0.527] | 0.519 [0.500; 0.538] | 0.2502 [0.2488; 0.2515] | 0.6935 [0.6908; 0.6962] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (d) logística (melhor baseline) | 0.69312 | 0.69352 | -0.00040 [-0.00293; +0.00197] | 0.634 | -0.34 | 0.632 |
| log_loss | (a) taxa base | 0.69374 | 0.69352 | +0.00022 [-0.00267; +0.00314] | 0.435 | +0.16 | 0.438 |
| brier | (d) logística (melhor baseline) | 0.24999 | 0.25019 | -0.00020 [-0.00145; +0.00097] | 0.633 | -0.34 | 0.632 |
| brier | (a) taxa base | 0.25030 | 0.25019 | +0.00011 [-0.00132; +0.00155] | 0.432 | +0.16 | 0.435 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (d) logística (diferença -0.00040, IC95 [-0.00293; +0.00197], DM p=0.632); por Brier = (d) logística (diferença -0.00020, IC95 [-0.00145; +0.00097], DM p=0.632).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | 2.0% | 0.3% | -0.8% | 0.02 [-0.49; 0.53] | 56.5 | 40.1% |
| LightGBM | 5.0% | 1.4% | -1.0% | 0.10 [-0.41; 0.62] | 120.0 | 45.0% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.499 [0.482; 0.516] | 0.498 [0.481; 0.514] | 0.480 [0.462; 0.498] | 0.2513 [0.2505; 0.2521] | 0.6957 [0.6941; 0.6975] |
| LightGBM | 0.510 [0.493; 0.527] | 0.508 [0.492; 0.524] | 0.502 [0.484; 0.519] | 0.2512 [0.2501; 0.2523] | 0.6956 [0.6933; 0.6979] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00245, IC95 [-0.00477; -0.00008], DM p=0.984); por Brier = (b) random walk (diferença -0.00120, IC95 [-0.00234; -0.00003], DM p=0.982).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.422 | 0.6938 | 0.558 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.504 | 0.6902 | 0.536 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.510 | 0.6929 | 0.529 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.519 | 0.6879 | 0.534 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.528 | 0.6899 | 0.528 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.518 | 0.6933 | 0.526 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.46 | 0.52 | 0.48 | 0.42 | 0.43 | 0.48 | 0.50 | 0.50 | 0.50 | 0.51 | 0.46 | 0.53 | 0.52 | 0.49 | 0.50 |
| LightGBM | 0.50 | 0.55 | 0.46 | 0.52 | 0.50 | 0.45 | 0.51 | 0.55 | 0.53 | 0.51 | 0.51 | 0.57 | 0.51 | 0.50 | 0.51 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.481 [0.463; 0.500] | 0.6944 |
| LightGBM | 0.492 [0.472; 0.510] | 0.7030 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 8.9% | +0.00082 | +0.0050 |
| `fx_dist_ma21` | 7.4% | -0.00026 | -0.0015 |
| `fx_dist_ma63` | 7.3% | +0.00012 | +0.0019 |
| `focus_fx_eoy_gap` | 6.8% | +0.00009 | +0.0001 |
| `brent_ret_5d` | 6.5% | -0.00025 | -0.0014 |
| `fx_vol_21d` | 6.1% | +0.00034 | +0.0034 |
| `real_rate_exante` | 5.5% | -0.00002 | +0.0001 |
| `brent_ret_1d` | 5.3% | +0.00037 | +0.0014 |
| `ewz_ret_1d` | 4.6% | +0.00010 | -0.0029 |
| `ipca_mom_pct` | 4.4% | -0.00015 | -0.0014 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00082), `brent_ret_1d` (+0.00037), `fx_vol_21d` (+0.00034), `dxy_ice_ret_1d` (+0.00016), `fx_dist_ma63` (+0.00012).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00893 | 0.00639 | -0.0106 [-0.0220; 0.0004] | 0.505 |
| LightGBM (l2) | 0.00890 | 0.00636 | -0.0019 [-0.0112; 0.0072] | 0.515 |

Tempo do horizonte: 162 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 9, 4/400 → 22, 8/100 → 24, 8/400 → 5; rodadas min/mediana/máx = 10/48/199. Logística, C escolhido: {1e-05: 23, 0.001: 14, 0.01: 8, 0.0001: 8, 0.1: 4, 1.0: 3}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.509 [0.480; 0.538] | 0.502 [0.475; 0.530] | 0.488 [0.456; 0.520] | 0.2547 [0.2506; 0.2587] | 0.7033 [0.6948; 0.7115] |
| LightGBM | 0.497 [0.468; 0.526] | 0.490 [0.464; 0.518] | 0.479 [0.448; 0.512] | 0.2543 [0.2512; 0.2572] | 0.7020 [0.6957; 0.7081] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70205 | -0.00890 [-0.01617; -0.00281] | 0.997 | -2.95 | 0.998 |
| log_loss | (a) taxa base | 0.69522 | 0.70205 | -0.00683 [-0.01396; -0.00093] | 0.987 | -2.30 | 0.989 |
| log_loss | (d) logística | 0.70330 | 0.70205 | +0.00125 [-0.00479; +0.00720] | 0.345 | +0.42 | 0.336 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25433 | -0.00433 [-0.00788; -0.00134] | 0.997 | -2.93 | 0.998 |
| brier | (a) taxa base | 0.25103 | 0.25433 | -0.00330 [-0.00680; -0.00042] | 0.986 | -2.26 | 0.988 |
| brier | (d) logística | 0.25474 | 0.25433 | +0.00042 [-0.00242; +0.00321] | 0.401 | +0.30 | 0.383 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00890, IC95 [-0.01617; -0.00281], DM p=0.998); por Brier = (b) random walk (diferença -0.00433, IC95 [-0.00788; -0.00134], DM p=0.998).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 1.1% | 0.8% | 0.6% | 0.06 [-0.46; 0.62] | 11.1 | 60.6% |
| LightGBM | -1.9% | -2.4% | -2.8% | -0.19 [-0.76; 0.37] | 17.9 | 60.6% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.507 [0.478; 0.539] | 0.488 [0.464; 0.513] | 0.484 [0.446; 0.522] | 0.2540 [0.2497; 0.2581] | 0.7017 [0.6929; 0.7101] |
| LightGBM | 0.510 [0.482; 0.539] | 0.496 [0.470; 0.523] | 0.483 [0.449; 0.518] | 0.2532 [0.2499; 0.2563] | 0.6998 [0.6933; 0.7062] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00664, IC95 [-0.01359; +0.00034], DM p=0.980); por Brier = (b) random walk (diferença -0.00320, IC95 [-0.00658; +0.00026], DM p=0.977).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.413 | 0.7309 | 0.578 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.319 | 0.7007 | 0.604 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.463 | 0.7010 | 0.487 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.280 | 0.7181 | 0.590 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.449 | 0.6826 | 0.616 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.426 | 0.7058 | 0.450 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.31 | 0.44 | 0.63 | 0.41 | 0.47 | 0.59 | 0.43 | 0.45 | 0.32 | 0.37 | 0.44 | 0.46 | 0.44 | 0.32 | 0.41 |
| LightGBM | 0.37 | 0.48 | 0.48 | 0.28 | 0.49 | 0.44 | 0.47 | 0.43 | 0.45 | 0.52 | 0.41 | 0.44 | 0.49 | 0.37 | 0.44 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.488 [0.454; 0.524] | 0.6943 |
| LightGBM | 0.520 [0.492; 0.548] | 0.6946 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `real_rate_exante` | 13.9% | +0.00001 | -0.0006 |
| `ipca_12m_pct` | 12.0% | -0.00117 | -0.0053 |
| `focus_fx_eoy_gap` | 10.8% | -0.00176 | -0.0116 |
| `focus_ipca_eoy_median` | 8.9% | -0.00018 | -0.0004 |
| `ipca_mom_pct` | 7.1% | -0.00073 | -0.0026 |
| `selic_eff_aa` | 6.4% | -0.00022 | -0.0008 |
| `fx_vol_21d` | 5.4% | +0.00033 | +0.0010 |
| `ewz_ret_5d` | 4.3% | +0.00035 | +0.0020 |
| `fx_dist_ma21` | 3.6% | -0.00085 | -0.0047 |
| `brent_ret_5d` | 3.3% | -0.00048 | +0.0009 |

Top 5 por permutação (Δ log loss): `ewz_ret_5d` (+0.00035), `fx_vol_21d` (+0.00033), `fx_dist_ma63` (+0.00030), `fx_ret_5d` (+0.00030), `focus_fx_month_gap` (+0.00017).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02070 | 0.01558 | -0.0469 [-0.0887; -0.0082] | 0.491 |
| LightGBM (l2) | 0.02044 | 0.01537 | -0.0210 [-0.0509; 0.0060] | 0.495 |

Tempo do horizonte: 144 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.519 [0.500; 0.538]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (d) logística (diferença -0.00040, IC95 [-0.00293; +0.00197], DM p=0.632); por Brier = (d) logística (diferença -0.00020, IC95 [-0.00145; +0.00097], DM p=0.632))
- **h=5:** LightGBM com AUC 0.479 [0.448; 0.512]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00890, IC95 [-0.01617; -0.00281], DM p=0.998); por Brier = (b) random walk (diferença -0.00433, IC95 [-0.00788; -0.00134], DM p=0.998))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
