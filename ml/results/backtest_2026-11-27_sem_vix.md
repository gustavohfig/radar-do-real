# Backtest walk-forward — 2026-11-27_sem_vix

- Extrato: `features_daily_20261128.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `8b9d1a4f8e5c`), extraído em 2026-11-28T00:24:55+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `vix`, `vix_*`
- 32 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dff`, `dgs2`, `dgs10`, `us_slope_10y_2y`, `diff_selic_dff`, `diff_cdi_dff`, `diff_selic_dgs2`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `brent_ret_1d`, `brent_ret_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 645 s.

## Ressalvas

- fx_spread_bps fora do modelo (Fase 8.1: artefato de microestrutura)

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 17, 4/400 → 13, 8/100 → 20, 8/400 → 10; rodadas min/mediana/máx = 10/64/279. Logística, C escolhido: {0.001: 21, 1e-05: 20, 0.0001: 13, 0.01: 6}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.502 [0.487; 0.519] | 0.504 [0.489; 0.520] | 0.505 [0.487; 0.523] | 0.2507 [0.2498; 0.2515] | 0.6945 [0.6927; 0.6962] |
| LightGBM | 0.512 [0.497; 0.529] | 0.513 [0.498; 0.530] | 0.516 [0.497; 0.534] | 0.2504 [0.2493; 0.2516] | 0.6940 [0.6917; 0.6963] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.69400 | -0.00085 [-0.00325; +0.00165] | 0.747 | -0.71 | 0.760 |
| log_loss | (a) taxa base | 0.69374 | 0.69400 | -0.00026 [-0.00259; +0.00209] | 0.568 | -0.22 | 0.586 |
| log_loss | (d) logística | 0.69448 | 0.69400 | +0.00048 [-0.00155; +0.00253] | 0.337 | +0.48 | 0.316 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25042 | -0.00042 [-0.00161; +0.00082] | 0.744 | -0.70 | 0.759 |
| brier | (a) taxa base | 0.25030 | 0.25042 | -0.00012 [-0.00128; +0.00104] | 0.566 | -0.21 | 0.584 |
| brier | (d) logística | 0.25066 | 0.25042 | +0.00024 [-0.00077; +0.00125] | 0.338 | +0.48 | 0.316 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00085, IC95 [-0.00325; +0.00165], DM p=0.760); por Brier = (b) random walk (diferença -0.00042, IC95 [-0.00161; +0.00082], DM p=0.759).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | -0.6% | -1.4% | -2.0% | -0.10 [-0.62; 0.43] | 27.9 | 40.3% |
| LightGBM | 4.9% | 1.9% | -0.1% | 0.13 [-0.36; 0.67] | 101.1 | 42.1% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.493 [0.477; 0.510] | 0.492 [0.477; 0.509] | 0.475 [0.457; 0.492] | 0.2513 [0.2505; 0.2521] | 0.6958 [0.6942; 0.6973] |
| LightGBM | 0.500 [0.483; 0.518] | 0.499 [0.482; 0.516] | 0.500 [0.482; 0.520] | 0.2516 [0.2504; 0.2527] | 0.6964 [0.6940; 0.6986] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00322, IC95 [-0.00564; -0.00098], DM p=0.997); por Brier = (b) random walk (diferença -0.00157, IC95 [-0.00275; -0.00045], DM p=0.997).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.411 | 0.6940 | 0.546 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.429 | 0.6967 | 0.556 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.482 | 0.6946 | 0.507 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.493 | 0.6909 | 0.570 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.492 | 0.6931 | 0.512 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.520 | 0.6928 | 0.522 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.46 | 0.52 | 0.48 | 0.41 | 0.46 | 0.46 | 0.46 | 0.47 | 0.43 | 0.52 | 0.44 | 0.49 | 0.50 | 0.45 | 0.46 |
| LightGBM | 0.48 | 0.54 | 0.45 | 0.49 | 0.52 | 0.44 | 0.46 | 0.54 | 0.49 | 0.51 | 0.51 | 0.56 | 0.51 | 0.50 | 0.51 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.479 [0.460; 0.501] | 0.6956 |
| LightGBM | 0.487 [0.467; 0.506] | 0.7043 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 10.1% | +0.00048 | +0.0036 |
| `brent_ret_5d` | 8.2% | -0.00007 | +0.0004 |
| `fx_dist_ma21` | 7.5% | -0.00031 | -0.0025 |
| `fx_dist_ma63` | 6.5% | +0.00015 | +0.0038 |
| `fx_vol_21d` | 5.8% | +0.00029 | +0.0043 |
| `focus_fx_eoy_gap` | 5.7% | -0.00001 | +0.0018 |
| `real_rate_exante` | 5.1% | +0.00000 | +0.0002 |
| `brent_ret_1d` | 4.4% | +0.00044 | +0.0011 |
| `ewz_ret_1d` | 3.8% | +0.00021 | +0.0008 |
| `ipca_mom_pct` | 3.5% | -0.00022 | -0.0023 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00048), `brent_ret_1d` (+0.00044), `ewz_ret_5d` (+0.00030), `fx_vol_21d` (+0.00029), `ewz_ret_1d` (+0.00021).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00894 | 0.00639 | -0.0121 [-0.0239; -0.0002] | 0.505 |
| LightGBM (l2) | 0.00891 | 0.00637 | -0.0053 [-0.0158; 0.0041] | 0.510 |

Tempo do horizonte: 320 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 23, 4/400 → 15, 8/100 → 19, 8/400 → 3; rodadas min/mediana/máx = 10/50/212. Logística, C escolhido: {1e-05: 25, 0.001: 14, 0.0001: 10, 0.01: 6, 1.0: 3, 0.1: 2}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.513 [0.485; 0.543] | 0.503 [0.476; 0.529] | 0.491 [0.455; 0.523] | 0.2543 [0.2504; 0.2580] | 0.7022 [0.6941; 0.7100] |
| LightGBM | 0.489 [0.461; 0.520] | 0.481 [0.455; 0.508] | 0.479 [0.449; 0.509] | 0.2540 [0.2507; 0.2575] | 0.7015 [0.6946; 0.7086] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70153 | -0.00838 [-0.01552; -0.00163] | 0.993 | -2.51 | 0.994 |
| log_loss | (a) taxa base | 0.69522 | 0.70153 | -0.00631 [-0.01388; +0.00053] | 0.967 | -1.86 | 0.969 |
| log_loss | (d) logística | 0.70216 | 0.70153 | +0.00063 [-0.00458; +0.00621] | 0.423 | +0.23 | 0.407 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25403 | -0.00403 [-0.00744; -0.00075] | 0.992 | -2.48 | 0.993 |
| brier | (a) taxa base | 0.25103 | 0.25403 | -0.00300 [-0.00664; +0.00028] | 0.964 | -1.81 | 0.965 |
| brier | (d) logística | 0.25426 | 0.25403 | +0.00023 [-0.00225; +0.00289] | 0.453 | +0.18 | 0.428 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00838, IC95 [-0.01552; -0.00163], DM p=0.994); por Brier = (b) random walk (diferença -0.00403, IC95 [-0.00744; -0.00075], DM p=0.993).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 2.6% | 2.4% | 2.3% | 0.18 [-0.35; 0.69] | 6.2 | 66.2% |
| LightGBM | -1.4% | -1.8% | -2.1% | -0.14 [-0.66; 0.41] | 14.5 | 62.1% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.508 [0.480; 0.541] | 0.491 [0.465; 0.516] | 0.473 [0.439; 0.509] | 0.2543 [0.2502; 0.2584] | 0.7022 [0.6939; 0.7107] |
| LightGBM | 0.518 [0.489; 0.548] | 0.499 [0.479; 0.522] | 0.487 [0.455; 0.520] | 0.2529 [0.2496; 0.2562] | 0.6991 [0.6925; 0.7058] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00595, IC95 [-0.01320; +0.00073], DM p=0.965); por Brier = (b) random walk (diferença -0.00287, IC95 [-0.00648; +0.00041], DM p=0.962).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.400 | 0.7261 | 0.590 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.314 | 0.7086 | 0.612 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.466 | 0.7043 | 0.494 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.355 | 0.7178 | 0.590 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.375 | 0.6921 | 0.612 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.439 | 0.7045 | 0.454 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.31 | 0.44 | 0.64 | 0.40 | 0.49 | 0.52 | 0.39 | 0.44 | 0.31 | 0.35 | 0.38 | 0.49 | 0.45 | 0.39 | 0.39 |
| LightGBM | 0.33 | 0.46 | 0.58 | 0.36 | 0.51 | 0.41 | 0.43 | 0.49 | 0.38 | 0.50 | 0.34 | 0.43 | 0.52 | 0.31 | 0.48 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.491 [0.457; 0.526] | 0.6939 |
| LightGBM | 0.523 [0.492; 0.553] | 0.6962 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `real_rate_exante` | 11.7% | +0.00039 | +0.0017 |
| `focus_fx_eoy_gap` | 10.2% | -0.00139 | -0.0083 |
| `dgs10` | 9.8% | +0.00010 | -0.0022 |
| `us_slope_10y_2y` | 6.3% | +0.00001 | -0.0000 |
| `focus_ipca_eoy_median` | 6.2% | -0.00031 | -0.0023 |
| `ipca_mom_pct` | 5.4% | -0.00089 | -0.0046 |
| `diff_selic_dgs2` | 5.2% | -0.00021 | -0.0020 |
| `ipca_12m_pct` | 4.7% | -0.00133 | -0.0083 |
| `fx_vol_21d` | 4.4% | +0.00018 | +0.0006 |
| `ewz_ret_5d` | 3.9% | +0.00099 | +0.0056 |

Top 5 por permutação (Δ log loss): `ewz_ret_5d` (+0.00099), `fx_dist_ma63` (+0.00041), `real_rate_exante` (+0.00039), `fx_ret_5d` (+0.00018), `fx_vol_21d` (+0.00018).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02077 | 0.01560 | -0.0536 [-0.0999; -0.0136] | 0.500 |
| LightGBM (l2) | 0.02058 | 0.01548 | -0.0346 [-0.0698; -0.0033] | 0.489 |

Tempo do horizonte: 324 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.516 [0.497; 0.534]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00085, IC95 [-0.00325; +0.00165], DM p=0.760); por Brier = (b) random walk (diferença -0.00042, IC95 [-0.00161; +0.00082], DM p=0.759))
- **h=5:** LightGBM com AUC 0.479 [0.449; 0.509]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00838, IC95 [-0.01552; -0.00163], DM p=0.994); por Brier = (b) random walk (diferença -0.00403, IC95 [-0.00744; -0.00075], DM p=0.993))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
