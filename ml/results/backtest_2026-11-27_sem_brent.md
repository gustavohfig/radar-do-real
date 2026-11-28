# Backtest walk-forward — 2026-11-27_sem_brent

- Extrato: `features_daily_20261128.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `8b9d1a4f8e5c`), extraído em 2026-11-28T00:24:55+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `brent_*`
- 32 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dff`, `dgs2`, `dgs10`, `us_slope_10y_2y`, `diff_selic_dff`, `diff_cdi_dff`, `diff_selic_dgs2`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `vix`, `vix_chg_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 510 s.

## Ressalvas

- fx_spread_bps fora do modelo (Fase 8.1: artefato de microestrutura)

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 16, 4/400 → 18, 8/100 → 18, 8/400 → 8; rodadas min/mediana/máx = 10/53/342. Logística, C escolhido: {1e-05: 19, 0.0001: 19, 0.001: 19, 0.01: 3}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.505 [0.489; 0.520] | 0.506 [0.490; 0.522] | 0.502 [0.484; 0.519] | 0.2508 [0.2499; 0.2518] | 0.6948 [0.6930; 0.6968] |
| LightGBM | 0.505 [0.489; 0.522] | 0.506 [0.490; 0.522] | 0.510 [0.493; 0.528] | 0.2507 [0.2497; 0.2517] | 0.6945 [0.6925; 0.6965] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.69450 | -0.00136 [-0.00359; +0.00088] | 0.890 | -1.21 | 0.887 |
| log_loss | (a) taxa base | 0.69374 | 0.69450 | -0.00076 [-0.00294; +0.00135] | 0.757 | -0.69 | 0.756 |
| log_loss | (d) logística | 0.69483 | 0.69450 | +0.00033 [-0.00151; +0.00208] | 0.342 | +0.36 | 0.358 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25067 | -0.00067 [-0.00178; +0.00044] | 0.889 | -1.20 | 0.886 |
| brier | (a) taxa base | 0.25030 | 0.25067 | -0.00037 [-0.00146; +0.00068] | 0.751 | -0.68 | 0.752 |
| brier | (d) logística | 0.25083 | 0.25067 | +0.00016 [-0.00075; +0.00102] | 0.344 | +0.35 | 0.363 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00136, IC95 [-0.00359; +0.00088], DM p=0.887); por Brier = (b) random walk (diferença -0.00067, IC95 [-0.00178; +0.00044], DM p=0.886).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | 1.1% | 0.3% | -0.2% | 0.02 [-0.49; 0.54] | 24.4 | 43.3% |
| LightGBM | 2.6% | -0.5% | -2.5% | -0.03 [-0.55; 0.47] | 101.7 | 45.0% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.489 [0.473; 0.505] | 0.488 [0.473; 0.504] | 0.474 [0.457; 0.492] | 0.2517 [0.2508; 0.2527] | 0.6966 [0.6947; 0.6986] |
| LightGBM | 0.492 [0.475; 0.509] | 0.490 [0.474; 0.506] | 0.492 [0.474; 0.511] | 0.2516 [0.2506; 0.2526] | 0.6964 [0.6943; 0.6984] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00322, IC95 [-0.00538; -0.00106], DM p=0.999); por Brier = (b) random walk (diferença -0.00159, IC95 [-0.00266; -0.00052], DM p=0.999).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.420 | 0.6974 | 0.550 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.424 | 0.6995 | 0.548 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.478 | 0.6942 | 0.503 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.501 | 0.6906 | 0.542 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.508 | 0.6933 | 0.512 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.506 | 0.6944 | 0.510 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.45 | 0.52 | 0.49 | 0.42 | 0.48 | 0.45 | 0.46 | 0.49 | 0.42 | 0.48 | 0.45 | 0.47 | 0.48 | 0.45 | 0.49 |
| LightGBM | 0.44 | 0.53 | 0.47 | 0.50 | 0.50 | 0.46 | 0.47 | 0.55 | 0.51 | 0.51 | 0.48 | 0.55 | 0.49 | 0.50 | 0.55 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.476 [0.457; 0.498] | 0.6957 |
| LightGBM | 0.491 [0.472; 0.510] | 0.7031 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 9.9% | +0.00044 | +0.0030 |
| `fx_dist_ma21` | 8.7% | -0.00040 | +0.0001 |
| `fx_dist_ma63` | 7.2% | +0.00022 | +0.0022 |
| `focus_fx_eoy_gap` | 5.6% | -0.00003 | +0.0000 |
| `real_rate_exante` | 5.3% | -0.00001 | +0.0004 |
| `vix` | 4.9% | -0.00001 | -0.0003 |
| `fx_vol_21d` | 4.8% | +0.00019 | +0.0027 |
| `ewz_ret_1d` | 4.1% | +0.00030 | +0.0008 |
| `vix_chg_5d` | 4.0% | +0.00037 | +0.0022 |
| `ipca_mom_pct` | 4.0% | -0.00013 | -0.0006 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00044), `vix_chg_5d` (+0.00037), `ewz_ret_1d` (+0.00030), `ewz_ret_5d` (+0.00024), `fx_dist_ma63` (+0.00022).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00895 | 0.00640 | -0.0145 [-0.0265; -0.0020] | 0.498 |
| LightGBM (l2) | 0.00890 | 0.00636 | -0.0029 [-0.0113; 0.0052] | 0.507 |

Tempo do horizonte: 168 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 24, 4/400 → 13, 8/100 → 21, 8/400 → 2; rodadas min/mediana/máx = 10/42/252. Logística, C escolhido: {1e-05: 25, 0.001: 13, 0.0001: 10, 0.01: 6, 1.0: 3, 0.1: 3}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.511 [0.483; 0.541] | 0.500 [0.473; 0.528] | 0.491 [0.456; 0.524] | 0.2542 [0.2502; 0.2581] | 0.7021 [0.6939; 0.7103] |
| LightGBM | 0.478 [0.448; 0.507] | 0.471 [0.444; 0.497] | 0.469 [0.438; 0.500] | 0.2544 [0.2511; 0.2577] | 0.7022 [0.6954; 0.7088] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70216 | -0.00901 [-0.01529; -0.00275] | 0.999 | -2.85 | 0.998 |
| log_loss | (a) taxa base | 0.69522 | 0.70216 | -0.00694 [-0.01380; -0.00061] | 0.984 | -2.16 | 0.985 |
| log_loss | (d) logística | 0.70211 | 0.70216 | -0.00004 [-0.00582; +0.00603] | 0.521 | -0.01 | 0.506 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25440 | -0.00440 [-0.00748; -0.00132] | 0.999 | -2.85 | 0.998 |
| brier | (a) taxa base | 0.25103 | 0.25440 | -0.00337 [-0.00675; -0.00030] | 0.984 | -2.14 | 0.984 |
| brier | (d) logística | 0.25421 | 0.25440 | -0.00020 [-0.00300; +0.00274] | 0.570 | -0.14 | 0.555 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00901, IC95 [-0.01529; -0.00275], DM p=0.998); por Brier = (b) random walk (diferença -0.00440, IC95 [-0.00748; -0.00132], DM p=0.998).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 1.9% | 1.7% | 1.6% | 0.13 [-0.39; 0.65] | 6.7 | 66.4% |
| LightGBM | -3.8% | -4.2% | -4.5% | -0.32 [-0.86; 0.20] | 15.5 | 60.2% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.506 [0.477; 0.538] | 0.486 [0.461; 0.512] | 0.485 [0.451; 0.521] | 0.2531 [0.2489; 0.2571] | 0.6997 [0.6909; 0.7082] |
| LightGBM | 0.508 [0.479; 0.538] | 0.488 [0.467; 0.508] | 0.478 [0.445; 0.511] | 0.2531 [0.2498; 0.2562] | 0.6995 [0.6930; 0.7057] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00632, IC95 [-0.01312; +0.00001], DM p=0.976); por Brier = (b) random walk (diferença -0.00308, IC95 [-0.00642; +0.00004], DM p=0.975).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.416 | 0.7225 | 0.594 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.334 | 0.7086 | 0.608 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.474 | 0.7045 | 0.491 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.411 | 0.7032 | 0.586 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.345 | 0.6944 | 0.604 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.428 | 0.7050 | 0.451 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.32 | 0.45 | 0.62 | 0.42 | 0.49 | 0.51 | 0.41 | 0.45 | 0.33 | 0.39 | 0.45 | 0.48 | 0.45 | 0.41 | 0.41 |
| LightGBM | 0.33 | 0.49 | 0.53 | 0.41 | 0.50 | 0.41 | 0.36 | 0.46 | 0.34 | 0.45 | 0.34 | 0.41 | 0.49 | 0.38 | 0.43 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.487 [0.453; 0.524] | 0.6943 |
| LightGBM | 0.524 [0.494; 0.553] | 0.6969 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `real_rate_exante` | 10.7% | +0.00030 | +0.0013 |
| `focus_fx_eoy_gap` | 9.7% | -0.00144 | -0.0101 |
| `dgs10` | 9.2% | +0.00012 | -0.0007 |
| `focus_ipca_eoy_median` | 6.2% | -0.00023 | -0.0012 |
| `vix` | 5.9% | +0.00061 | +0.0017 |
| `ipca_mom_pct` | 5.6% | -0.00097 | -0.0048 |
| `us_slope_10y_2y` | 5.6% | +0.00006 | +0.0003 |
| `diff_selic_dgs2` | 4.6% | -0.00024 | -0.0026 |
| `ipca_12m_pct` | 4.2% | -0.00101 | -0.0061 |
| `selic_eff_aa` | 3.6% | -0.00005 | -0.0006 |

Top 5 por permutação (Δ log loss): `vix` (+0.00061), `ewz_ret_5d` (+0.00059), `fx_dist_ma63` (+0.00031), `real_rate_exante` (+0.00030), `fx_vol_21d` (+0.00020).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02079 | 0.01561 | -0.0559 [-0.0998; -0.0156] | 0.504 |
| LightGBM (l2) | 0.02059 | 0.01550 | -0.0358 [-0.0735; -0.0037] | 0.500 |

Tempo do horizonte: 341 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.510 [0.493; 0.528]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00136, IC95 [-0.00359; +0.00088], DM p=0.887); por Brier = (b) random walk (diferença -0.00067, IC95 [-0.00178; +0.00044], DM p=0.886))
- **h=5:** LightGBM com AUC 0.469 [0.438; 0.500]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00901, IC95 [-0.01529; -0.00275], DM p=0.998); por Brier = (b) random walk (diferença -0.00440, IC95 [-0.00748; -0.00132], DM p=0.998))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
