# Backtest walk-forward — 2026-11-27_sem_fred_diario

- Extrato: `features_daily_20261128.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `8b9d1a4f8e5c`), extraído em 2026-11-28T00:24:55+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `dff`, `dgs2`, `dgs10`, `vix`, `vix_*`, `us_slope_*`, `diff_*_dff`, `diff_*_dgs2`
- 25 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `brent_ret_1d`, `brent_ret_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 420 s.

## Ressalvas

- fx_spread_bps fora do modelo (Fase 8.1: artefato de microestrutura)

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 19, 4/400 → 14, 8/100 → 18, 8/400 → 9; rodadas min/mediana/máx = 10/66/243. Logística, C escolhido: {0.001: 27, 1e-05: 15, 0.0001: 7, 0.01: 5, 0.1: 4, 1.0: 2}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.512 [0.497; 0.528] | 0.514 [0.498; 0.529] | 0.518 [0.500; 0.535] | 0.2500 [0.2491; 0.2508] | 0.6932 [0.6914; 0.6948] |
| LightGBM | 0.513 [0.497; 0.530] | 0.514 [0.498; 0.530] | 0.520 [0.500; 0.539] | 0.2503 [0.2489; 0.2516] | 0.6937 [0.6910; 0.6964] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.69370 | -0.00056 [-0.00351; +0.00226] | 0.652 | -0.41 | 0.659 |
| log_loss | (a) taxa base | 0.69374 | 0.69370 | +0.00004 [-0.00294; +0.00285] | 0.487 | +0.03 | 0.489 |
| log_loss | (d) logística | 0.69315 | 0.69370 | -0.00055 [-0.00296; +0.00191] | 0.681 | -0.48 | 0.683 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25027 | -0.00027 [-0.00173; +0.00113] | 0.651 | -0.40 | 0.654 |
| brier | (a) taxa base | 0.25030 | 0.25027 | +0.00003 [-0.00144; +0.00143] | 0.479 | +0.05 | 0.481 |
| brier | (d) logística | 0.25000 | 0.25027 | -0.00027 [-0.00146; +0.00095] | 0.678 | -0.46 | 0.678 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00056, IC95 [-0.00351; +0.00226], DM p=0.659); por Brier = (b) random walk (diferença -0.00027, IC95 [-0.00173; +0.00113], DM p=0.654).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | 2.2% | 0.5% | -0.7% | 0.03 [-0.48; 0.55] | 57.3 | 40.3% |
| LightGBM | 4.8% | 1.1% | -1.3% | 0.08 [-0.41; 0.56] | 122.6 | 44.6% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.497 [0.480; 0.514] | 0.496 [0.480; 0.512] | 0.490 [0.472; 0.509] | 0.2511 [0.2501; 0.2520] | 0.6953 [0.6934; 0.6972] |
| LightGBM | 0.514 [0.497; 0.530] | 0.513 [0.496; 0.529] | 0.509 [0.491; 0.528] | 0.2509 [0.2497; 0.2520] | 0.6949 [0.6926; 0.6972] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00177, IC95 [-0.00413; +0.00062], DM p=0.935); por Brier = (b) random walk (diferença -0.00087, IC95 [-0.00204; +0.00032], DM p=0.932).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.419 | 0.6939 | 0.558 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.502 | 0.6903 | 0.532 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.508 | 0.6930 | 0.527 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.497 | 0.6928 | 0.514 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.506 | 0.6917 | 0.512 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.514 | 0.6938 | 0.529 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.46 | 0.52 | 0.48 | 0.42 | 0.44 | 0.48 | 0.51 | 0.51 | 0.50 | 0.51 | 0.46 | 0.52 | 0.53 | 0.49 | 0.50 |
| LightGBM | 0.51 | 0.58 | 0.46 | 0.50 | 0.53 | 0.44 | 0.53 | 0.54 | 0.51 | 0.52 | 0.49 | 0.59 | 0.50 | 0.52 | 0.48 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.477 [0.459; 0.497] | 0.6950 |
| LightGBM | 0.490 [0.469; 0.509] | 0.7035 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 10.1% | +0.00075 | +0.0045 |
| `fx_dist_ma21` | 9.7% | -0.00020 | -0.0029 |
| `fx_dist_ma63` | 7.6% | +0.00009 | +0.0029 |
| `focus_fx_eoy_gap` | 6.8% | +0.00012 | +0.0008 |
| `brent_ret_5d` | 6.8% | -0.00014 | +0.0001 |
| `real_rate_exante` | 6.1% | +0.00006 | +0.0005 |
| `brent_ret_1d` | 6.0% | +0.00055 | +0.0034 |
| `fx_vol_21d` | 5.4% | +0.00044 | +0.0039 |
| `focus_ipca_eoy_median` | 4.2% | -0.00001 | +0.0002 |
| `ewz_ret_1d` | 4.2% | -0.00019 | -0.0031 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00075), `brent_ret_1d` (+0.00055), `fx_vol_21d` (+0.00044), `dxy_ice_ret_1d` (+0.00021), `ewz_ret_5d` (+0.00017).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00894 | 0.00639 | -0.0116 [-0.0227; -0.0003] | 0.502 |
| LightGBM (l2) | 0.00890 | 0.00636 | -0.0023 [-0.0116; 0.0068] | 0.525 |

Tempo do horizonte: 147 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 14, 4/400 → 23, 8/100 → 17, 8/400 → 6; rodadas min/mediana/máx = 10/60/316. Logística, C escolhido: {1e-05: 24, 0.001: 15, 0.01: 8, 0.0001: 8, 0.1: 3, 1.0: 2}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.507 [0.478; 0.536] | 0.500 [0.473; 0.527] | 0.487 [0.456; 0.520] | 0.2544 [0.2505; 0.2582] | 0.7025 [0.6944; 0.7105] |
| LightGBM | 0.494 [0.464; 0.526] | 0.486 [0.459; 0.514] | 0.479 [0.448; 0.511] | 0.2555 [0.2520; 0.2590] | 0.7045 [0.6974; 0.7116] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70453 | -0.01138 [-0.01940; -0.00489] | 1.000 | -3.17 | 0.999 |
| log_loss | (a) taxa base | 0.69522 | 0.70453 | -0.00932 [-0.01724; -0.00233] | 0.995 | -2.51 | 0.994 |
| log_loss | (d) logística | 0.70252 | 0.70453 | -0.00201 [-0.00854; +0.00431] | 0.718 | -0.60 | 0.725 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25545 | -0.00545 [-0.00931; -0.00231] | 1.000 | -3.13 | 0.999 |
| brier | (a) taxa base | 0.25103 | 0.25545 | -0.00442 [-0.00834; -0.00099] | 0.993 | -2.45 | 0.993 |
| brier | (d) logística | 0.25445 | 0.25545 | -0.00101 [-0.00414; +0.00196] | 0.728 | -0.63 | 0.735 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.01138, IC95 [-0.01940; -0.00489], DM p=0.999); por Brier = (b) random walk (diferença -0.00545, IC95 [-0.00931; -0.00231], DM p=0.999).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 1.2% | 0.9% | 0.7% | 0.07 [-0.45; 0.60] | 10.7 | 60.8% |
| LightGBM | -0.2% | -0.6% | -0.9% | -0.05 [-0.60; 0.51] | 15.0 | 62.3% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.507 [0.478; 0.539] | 0.489 [0.464; 0.513] | 0.483 [0.446; 0.521] | 0.2541 [0.2498; 0.2582] | 0.7019 [0.6930; 0.7104] |
| LightGBM | 0.496 [0.466; 0.525] | 0.478 [0.454; 0.502] | 0.469 [0.437; 0.502] | 0.2551 [0.2514; 0.2589] | 0.7039 [0.6963; 0.7114] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.01078, IC95 [-0.01812; -0.00340], DM p=0.998); por Brier = (b) random walk (diferença -0.00515, IC95 [-0.00882; -0.00154], DM p=0.998).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.417 | 0.7224 | 0.578 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.312 | 0.7008 | 0.608 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.459 | 0.7007 | 0.479 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.349 | 0.7104 | 0.590 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.372 | 0.6907 | 0.608 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.449 | 0.7050 | 0.470 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.31 | 0.43 | 0.63 | 0.42 | 0.47 | 0.60 | 0.43 | 0.45 | 0.31 | 0.37 | 0.44 | 0.46 | 0.45 | 0.33 | 0.40 |
| LightGBM | 0.36 | 0.45 | 0.51 | 0.35 | 0.46 | 0.45 | 0.50 | 0.49 | 0.37 | 0.50 | 0.49 | 0.41 | 0.53 | 0.36 | 0.45 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.488 [0.455; 0.524] | 0.6943 |
| LightGBM | 0.521 [0.494; 0.549] | 0.6950 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `focus_fx_eoy_gap` | 14.5% | -0.00114 | -0.0091 |
| `real_rate_exante` | 13.0% | -0.00002 | -0.0004 |
| `ipca_12m_pct` | 11.7% | -0.00204 | -0.0102 |
| `focus_ipca_eoy_median` | 9.6% | -0.00054 | -0.0022 |
| `ipca_mom_pct` | 6.9% | +0.00002 | -0.0026 |
| `fx_vol_21d` | 5.6% | -0.00039 | -0.0019 |
| `selic_eff_aa` | 4.4% | -0.00010 | -0.0002 |
| `fx_dist_ma21` | 4.2% | -0.00070 | -0.0030 |
| `cdi_aa` | 4.2% | -0.00003 | -0.0002 |
| `ewz_ret_5d` | 4.1% | +0.00053 | +0.0025 |

Top 5 por permutação (Δ log loss): `ewz_ret_5d` (+0.00053), `fx_ret_5d` (+0.00028), `ewz_ret_1d` (+0.00007), `ibov_ret_1d` (+0.00005), `focus_selic_eoy_median` (+0.00004).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02070 | 0.01558 | -0.0473 [-0.0898; -0.0078] | 0.490 |
| LightGBM (l2) | 0.02046 | 0.01540 | -0.0228 [-0.0507; 0.0031] | 0.496 |

Tempo do horizonte: 272 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.520 [0.500; 0.539]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00056, IC95 [-0.00351; +0.00226], DM p=0.659); por Brier = (b) random walk (diferença -0.00027, IC95 [-0.00173; +0.00113], DM p=0.654))
- **h=5:** LightGBM com AUC 0.479 [0.448; 0.511]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.01138, IC95 [-0.01940; -0.00489], DM p=0.999); por Brier = (b) random walk (diferença -0.00545, IC95 [-0.00931; -0.00231], DM p=0.999))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
