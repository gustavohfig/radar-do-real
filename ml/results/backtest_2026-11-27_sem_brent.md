# Backtest walk-forward — 2026-11-27_sem_brent

- Extrato: `features_daily_20261128.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `cfd3815ab966`), extraído em 2026-11-28T02:46:13+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `brent_*`
- 33 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dff`, `dgs2`, `dgs10`, `us_slope_10y_2y`, `diff_selic_dff`, `diff_cdi_dff`, `diff_selic_dgs2`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `vix`, `vix_chg_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_fx_month_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 51518 s.

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 20, 4/400 → 12, 8/100 → 23, 8/400 → 5; rodadas min/mediana/máx = 10/54/478. Logística, C escolhido: {0.001: 20, 1e-05: 19, 0.0001: 18, 0.01: 3}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.504 [0.488; 0.520] | 0.505 [0.490; 0.521] | 0.501 [0.483; 0.518] | 0.2509 [0.2500; 0.2518] | 0.6949 [0.6931; 0.6969] |
| LightGBM | 0.518 [0.502; 0.535] | 0.519 [0.502; 0.536] | 0.521 [0.502; 0.540] | 0.2499 [0.2486; 0.2511] | 0.6930 [0.6904; 0.6954] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.69299 | +0.00015 [-0.00237; +0.00277] | 0.421 | +0.12 | 0.451 |
| log_loss | (a) taxa base | 0.69374 | 0.69299 | +0.00075 [-0.00170; +0.00338] | 0.270 | +0.60 | 0.273 |
| log_loss | (d) logística | 0.69491 | 0.69299 | +0.00192 [-0.00038; +0.00431] | 0.060 | +1.71 | 0.044 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.24993 | +0.00007 [-0.00118; +0.00137] | 0.425 | +0.12 | 0.453 |
| brier | (a) taxa base | 0.25030 | 0.24993 | +0.00037 [-0.00085; +0.00167] | 0.272 | +0.60 | 0.274 |
| brier | (d) logística | 0.25087 | 0.24993 | +0.00094 [-0.00019; +0.00212] | 0.063 | +1.69 | 0.045 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença +0.00015, IC95 [-0.00237; +0.00277], DM p=0.451); por Brier = (b) random walk (diferença +0.00007, IC95 [-0.00118; +0.00137], DM p=0.453).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | 0.3% | -0.5% | -1.0% | -0.04 [-0.56; 0.48] | 27.4 | 44.0% |
| LightGBM | 5.0% | 1.6% | -0.7% | 0.11 [-0.41; 0.62] | 113.0 | 45.9% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.489 [0.474; 0.505] | 0.488 [0.473; 0.504] | 0.474 [0.457; 0.492] | 0.2517 [0.2508; 0.2527] | 0.6966 [0.6947; 0.6987] |
| LightGBM | 0.505 [0.489; 0.521] | 0.503 [0.488; 0.519] | 0.498 [0.480; 0.515] | 0.2511 [0.2502; 0.2521] | 0.6955 [0.6935; 0.6974] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00230, IC95 [-0.00435; -0.00034], DM p=0.986); por Brier = (b) random walk (diferença -0.00114, IC95 [-0.00215; -0.00016], DM p=0.986).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.421 | 0.6976 | 0.550 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.422 | 0.6996 | 0.552 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.478 | 0.6942 | 0.502 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.503 | 0.6906 | 0.514 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.516 | 0.6904 | 0.512 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.524 | 0.6925 | 0.515 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.45 | 0.51 | 0.49 | 0.42 | 0.48 | 0.45 | 0.46 | 0.49 | 0.42 | 0.48 | 0.45 | 0.47 | 0.48 | 0.45 | 0.49 |
| LightGBM | 0.49 | 0.56 | 0.50 | 0.50 | 0.53 | 0.44 | 0.51 | 0.56 | 0.52 | 0.50 | 0.49 | 0.61 | 0.48 | 0.51 | 0.54 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.481 [0.462; 0.503] | 0.6954 |
| LightGBM | 0.490 [0.471; 0.509] | 0.7034 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 8.9% | +0.00081 | +0.0041 |
| `fx_dist_ma21` | 8.2% | -0.00032 | +0.0004 |
| `fx_dist_ma63` | 7.9% | +0.00016 | +0.0032 |
| `vix` | 5.6% | +0.00007 | +0.0012 |
| `fx_vol_21d` | 5.4% | +0.00033 | +0.0030 |
| `real_rate_exante` | 5.0% | -0.00007 | -0.0005 |
| `vix_chg_5d` | 4.1% | +0.00047 | +0.0035 |
| `focus_fx_eoy_gap` | 4.1% | -0.00008 | +0.0004 |
| `ewz_ret_1d` | 3.9% | +0.00041 | +0.0011 |
| `focus_ipca_eoy_median` | 3.9% | -0.00016 | -0.0018 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00081), `vix_chg_5d` (+0.00047), `ewz_ret_1d` (+0.00041), `dxy_ice_ret_1d` (+0.00034), `fx_vol_21d` (+0.00033).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00895 | 0.00640 | -0.0147 [-0.0266; -0.0021] | 0.501 |
| LightGBM (l2) | 0.00891 | 0.00637 | -0.0047 [-0.0146; 0.0044] | 0.510 |

Tempo do horizonte: 51306 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 13, 4/400 → 21, 8/100 → 23, 8/400 → 3; rodadas min/mediana/máx = 10/44/274. Logística, C escolhido: {1e-05: 26, 0.001: 13, 0.0001: 10, 0.01: 8, 1.0: 2, 0.1: 1}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.513 [0.486; 0.542] | 0.502 [0.476; 0.529] | 0.490 [0.454; 0.524] | 0.2540 [0.2501; 0.2578] | 0.7017 [0.6936; 0.7094] |
| LightGBM | 0.502 [0.473; 0.531] | 0.493 [0.466; 0.519] | 0.477 [0.445; 0.508] | 0.2539 [0.2507; 0.2571] | 0.7011 [0.6947; 0.7077] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70109 | -0.00794 [-0.01429; -0.00186] | 0.995 | -2.59 | 0.995 |
| log_loss | (a) taxa base | 0.69522 | 0.70109 | -0.00588 [-0.01223; +0.00013] | 0.970 | -1.92 | 0.972 |
| log_loss | (d) logística | 0.70170 | 0.70109 | +0.00061 [-0.00484; +0.00613] | 0.426 | +0.22 | 0.413 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25387 | -0.00387 [-0.00699; -0.00089] | 0.995 | -2.58 | 0.995 |
| brier | (a) taxa base | 0.25103 | 0.25387 | -0.00284 [-0.00593; +0.00011] | 0.968 | -1.89 | 0.970 |
| brier | (d) logística | 0.25402 | 0.25387 | +0.00015 [-0.00244; +0.00276] | 0.468 | +0.11 | 0.456 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00794, IC95 [-0.01429; -0.00186], DM p=0.995); por Brier = (b) random walk (diferença -0.00387, IC95 [-0.00699; -0.00089], DM p=0.995).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 2.3% | 2.1% | 2.0% | 0.15 [-0.36; 0.67] | 6.6 | 66.7% |
| LightGBM | -0.4% | -0.9% | -1.2% | -0.07 [-0.60; 0.46] | 16.0 | 63.9% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.508 [0.478; 0.540] | 0.488 [0.462; 0.513] | 0.487 [0.453; 0.523] | 0.2530 [0.2488; 0.2570] | 0.6995 [0.6907; 0.7080] |
| LightGBM | 0.508 [0.478; 0.536] | 0.489 [0.466; 0.511] | 0.476 [0.440; 0.510] | 0.2539 [0.2506; 0.2574] | 0.7013 [0.6944; 0.7084] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00811, IC95 [-0.01565; -0.00121], DM p=0.992); por Brier = (b) random walk (diferença -0.00393, IC95 [-0.00766; -0.00050], DM p=0.991).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.415 | 0.7193 | 0.594 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.338 | 0.7086 | 0.608 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.468 | 0.7037 | 0.491 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.386 | 0.7046 | 0.594 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.375 | 0.6961 | 0.580 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.457 | 0.7012 | 0.487 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.32 | 0.45 | 0.62 | 0.42 | 0.48 | 0.50 | 0.41 | 0.45 | 0.34 | 0.38 | 0.42 | 0.47 | 0.44 | 0.41 | 0.41 |
| LightGBM | 0.34 | 0.47 | 0.50 | 0.39 | 0.51 | 0.43 | 0.41 | 0.45 | 0.38 | 0.49 | 0.37 | 0.44 | 0.48 | 0.48 | 0.44 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.489 [0.456; 0.527] | 0.6943 |
| LightGBM | 0.517 [0.487; 0.546] | 0.6978 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `real_rate_exante` | 12.5% | +0.00018 | +0.0014 |
| `us_slope_10y_2y` | 9.0% | +0.00003 | +0.0004 |
| `focus_fx_eoy_gap` | 6.9% | -0.00142 | -0.0096 |
| `vix` | 6.5% | +0.00047 | +0.0013 |
| `focus_ipca_eoy_median` | 6.3% | -0.00033 | -0.0022 |
| `dgs10` | 5.8% | -0.00010 | -0.0008 |
| `ipca_12m_pct` | 5.5% | -0.00152 | -0.0105 |
| `selic_eff_aa` | 4.2% | -0.00014 | -0.0003 |
| `dgs2` | 4.2% | +0.00003 | -0.0001 |
| `ipca_mom_pct` | 3.7% | -0.00060 | -0.0017 |

Top 5 por permutação (Δ log loss): `focus_fx_month_gap` (+0.00059), `vix` (+0.00047), `fx_dist_ma63` (+0.00041), `ewz_ret_5d` (+0.00026), `fx_vol_21d` (+0.00019).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02079 | 0.01561 | -0.0557 [-0.0992; -0.0149] | 0.501 |
| LightGBM (l2) | 0.02048 | 0.01538 | -0.0244 [-0.0548; 0.0018] | 0.510 |

Tempo do horizonte: 211 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.521 [0.502; 0.540]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença +0.00015, IC95 [-0.00237; +0.00277], DM p=0.451); por Brier = (b) random walk (diferença +0.00007, IC95 [-0.00118; +0.00137], DM p=0.453))
- **h=5:** LightGBM com AUC 0.477 [0.445; 0.508]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00794, IC95 [-0.01429; -0.00186], DM p=0.995); por Brier = (b) random walk (diferença -0.00387, IC95 [-0.00699; -0.00089], DM p=0.995))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
