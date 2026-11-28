# Backtest walk-forward — 2026-11-27_sem_vix

- Extrato: `features_daily_20261127.parquet` de `radar.duckdb:gold.features_daily` (8112 linhas, 1994-07-01 a 2026-11-26, sha256 `8b9d1a4f8e5c`), extraído em 2026-11-27T23:20:41+00:00
- Dados: `is_complete` e alvo não nulo, a partir de 2007-01-01. Teste fora da amostra a partir de 2012-01-01. Re-treino `QS` (trimestral), janela expansiva (principal) e rolante de 5 anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia do teste (descarta as h últimas linhas).
- Tuning: só dentro do treino, em 2 blocos anuais de validação temporal com purge. IC95: bootstrap em blocos circulares de 20 dias úteis, 1000 réplicas, pareado entre modelos. Custo: 3 bps por unidade de mudança de posição. Semente 20261127.
- Excluídas além do padrão: `vix`, `vix_*`
- 33 features (descobertas das colunas do gold): `day_of_week`, `fx_ret_1d`, `fx_ret_5d`, `fx_ret_21d`, `fx_vol_21d`, `fx_dist_ma21`, `fx_dist_ma63`, `fx_spread_bps`, `selic_target`, `selic_eff_aa`, `cdi_aa`, `dff`, `dgs2`, `dgs10`, `us_slope_10y_2y`, `diff_selic_dff`, `diff_cdi_dff`, `diff_selic_dgs2`, `dtwexbgs_ret_5obs`, `dxy_ice_ret_1d`, `dxy_ice_ret_5d`, `brent_ret_1d`, `brent_ret_5d`, `ibov_ret_1d`, `ibov_ret_5d`, `ewz_ret_1d`, `ewz_ret_5d`, `focus_fx_eoy_gap`, `focus_selic_eoy_median`, `focus_ipca_eoy_median`, `real_rate_exante`, `ipca_mom_pct`, `ipca_12m_pct`
- Versões: lightgbm 4.7.0, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Tempo total: 334 s.

## Horizonte 1 dia(s) útil(eis) — `target_up_1d`

- Dataset: 4837 dias (50.1% de alta no total). Teste: 3731 dias (2012-01-02 a 2026-11-25, 50.8% de alta). 60 re-treinos; treino de 1105 a 4799 linhas (expansiva) e 1105 a 1254 (rolante). Purge aplicado: 1–1 linhas (esperado 1); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 16, 4/400 → 20, 8/100 → 19, 8/400 → 5; rodadas min/mediana/máx = 10/64/196. Logística, C escolhido: {1e-05: 21, 0.001: 19, 0.0001: 16, 0.01: 4}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.475 [0.457; 0.494] | 0.2503 [0.2501; 0.2506] | 0.6937 [0.6933; 0.6942] |
| (b) random walk | 0.481 [0.466; 0.497] | 0.480 [0.465; 0.496] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.531] | 0.514 [0.500; 0.530] | 0.498 [0.482; 0.514] | 0.2505 [0.2496; 0.2512] | 0.6941 [0.6924; 0.6955] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.487; 0.517] | 0.484 [0.464; 0.505] | 0.2504 [0.2501; 0.2508] | 0.6940 [0.6933; 0.6947] |
| (d) logística | 0.503 [0.488; 0.519] | 0.505 [0.490; 0.521] | 0.503 [0.485; 0.521] | 0.2506 [0.2497; 0.2514] | 0.6944 [0.6926; 0.6960] |
| LightGBM | 0.508 [0.490; 0.525] | 0.509 [0.492; 0.526] | 0.511 [0.492; 0.530] | 0.2505 [0.2493; 0.2517] | 0.6942 [0.6917; 0.6967] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.69425 | -0.00110 [-0.00364; +0.00142] | 0.796 | -0.88 | 0.811 |
| log_loss | (a) taxa base | 0.69374 | 0.69425 | -0.00050 [-0.00297; +0.00205] | 0.660 | -0.41 | 0.660 |
| log_loss | (d) logística | 0.69436 | 0.69425 | +0.00012 [-0.00206; +0.00233] | 0.450 | +0.11 | 0.457 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25055 | -0.00055 [-0.00181; +0.00070] | 0.799 | -0.89 | 0.813 |
| brier | (a) taxa base | 0.25030 | 0.25055 | -0.00025 [-0.00148; +0.00102] | 0.660 | -0.41 | 0.661 |
| brier | (d) logística | 0.25060 | 0.25055 | +0.00005 [-0.00102; +0.00116] | 0.455 | +0.10 | 0.461 |

**Veredito h=1: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00110, IC95 [-0.00364; +0.00142], DM p=0.811); por Brier = (b) random walk (diferença -0.00055, IC95 [-0.00181; +0.00070], DM p=0.813).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.6% | 7.6% | 7.6% | 0.54 [0.03; 1.07] | 0 | 100% |
| (a) taxa base | -6.9% | -6.9% | -7.0% | -0.49 [-1.00; 0.04] | 1.1 | 60.4% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | 12.1% | 4.7% | -0.2% | 0.33 [-0.09; 0.79] | 245.1 | 50.8% |
| (c) momentum 5d | 2.4% | -0.4% | -2.3% | -0.03 [-0.57; 0.47] | 93.8 | 53.3% |
| (d) logística | -0.1% | -0.9% | -1.3% | -0.06 [-0.58; 0.47] | 23.8 | 40.8% |
| LightGBM | 3.4% | 0.3% | -1.7% | 0.02 [-0.46; 0.53] | 101.2 | 42.5% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.476 [0.459; 0.494] | 0.2506 [0.2502; 0.2511] | 0.6944 [0.6935; 0.6954] |
| (b) random walk | 0.496 [0.479; 0.514] | 0.494 [0.478; 0.510] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.514 [0.500; 0.530] | 0.514 [0.500; 0.530] | 0.501 [0.485; 0.519] | 0.2511 [0.2501; 0.2520] | 0.6954 [0.6934; 0.6973] |
| (c) momentum 5d | 0.504 [0.488; 0.519] | 0.503 [0.488; 0.518] | 0.482 [0.462; 0.500] | 0.2510 [0.2504; 0.2517] | 0.6952 [0.6939; 0.6966] |
| (d) logística | 0.494 [0.478; 0.511] | 0.493 [0.477; 0.509] | 0.479 [0.462; 0.496] | 0.2513 [0.2505; 0.2520] | 0.6957 [0.6941; 0.6972] |
| LightGBM | 0.502 [0.486; 0.519] | 0.501 [0.486; 0.518] | 0.496 [0.479; 0.514] | 0.2517 [0.2506; 0.2527] | 0.6965 [0.6943; 0.6986] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00336, IC95 [-0.00557; -0.00117], DM p=0.999); por Brier = (b) random walk (diferença -0.00165, IC95 [-0.00274; -0.00056], DM p=0.999).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 55.0% | 0.413 | 0.6939 | 0.414 |
| (a) taxa base | 2020 (covid) | 250 | 55.6% | 0.417 | 0.6928 | 0.556 |
| (a) taxa base | 2022-2026 | 1227 | 48.2% | 0.457 | 0.6937 | 0.469 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 55.0% | 0.487 | 0.6912 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 55.6% | 0.464 | 0.6923 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1227 | 48.2% | 0.481 | 0.6947 | 0.504 |
| (d) logística | 2015 (crise fiscal) | 249 | 55.0% | 0.408 | 0.6942 | 0.550 |
| (d) logística | 2020 (covid) | 250 | 55.6% | 0.430 | 0.6966 | 0.556 |
| (d) logística | 2022-2026 | 1227 | 48.2% | 0.473 | 0.6949 | 0.507 |
| LightGBM | 2015 (crise fiscal) | 249 | 55.0% | 0.518 | 0.6885 | 0.546 |
| LightGBM | 2020 (covid) | 250 | 55.6% | 0.511 | 0.6908 | 0.520 |
| LightGBM | 2022-2026 | 1227 | 48.2% | 0.515 | 0.6936 | 0.514 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.46 | 0.50 | 0.50 | 0.41 | 0.50 | 0.49 | 0.44 | 0.48 | 0.42 | 0.49 | 0.45 | 0.44 | 0.53 | 0.44 | 0.50 |
| (c) momentum 1d | 0.48 | 0.54 | 0.45 | 0.49 | 0.46 | 0.47 | 0.45 | 0.49 | 0.46 | 0.58 | 0.48 | 0.48 | 0.45 | 0.48 | 0.46 |
| (d) logística | 0.45 | 0.52 | 0.49 | 0.41 | 0.49 | 0.45 | 0.46 | 0.48 | 0.43 | 0.52 | 0.45 | 0.47 | 0.50 | 0.45 | 0.46 |
| LightGBM | 0.45 | 0.55 | 0.45 | 0.52 | 0.51 | 0.45 | 0.49 | 0.50 | 0.51 | 0.50 | 0.48 | 0.58 | 0.49 | 0.49 | 0.51 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.482 [0.462; 0.504] | 0.6954 |
| LightGBM | 0.487 [0.467; 0.506] | 0.7050 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `fx_ret_1d` | 11.6% | +0.00065 | +0.0037 |
| `fx_dist_ma21` | 8.2% | -0.00025 | -0.0020 |
| `fx_dist_ma63` | 7.2% | -0.00015 | +0.0003 |
| `brent_ret_5d` | 6.8% | -0.00021 | -0.0021 |
| `focus_fx_eoy_gap` | 6.3% | -0.00001 | +0.0016 |
| `fx_vol_21d` | 5.3% | +0.00043 | +0.0026 |
| `real_rate_exante` | 5.1% | -0.00003 | -0.0002 |
| `brent_ret_1d` | 4.7% | +0.00055 | +0.0019 |
| `ewz_ret_1d` | 3.5% | -0.00018 | -0.0027 |
| `focus_ipca_eoy_median` | 3.4% | -0.00008 | -0.0013 |

Top 5 por permutação (Δ log loss): `fx_ret_1d` (+0.00065), `brent_ret_1d` (+0.00055), `fx_vol_21d` (+0.00043), `ewz_ret_5d` (+0.00008), `dgs2` (+0.00007).

### Secundário: regressão de `target_ret_1d` (janela expansiva, n=3731)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.00889 | 0.00635 | 0.0003 [-0.0015; 0.0023] | 0.503 |
| (b) random walk | 0.00889 | 0.00635 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.00888 | 0.00636 | 0.0020 [-0.0030; 0.0067] | 0.512 |
| (c) momentum 5d | 0.00889 | 0.00635 | -0.0002 [-0.0029; 0.0029] | 0.503 |
| (d) ridge | 0.00895 | 0.00640 | -0.0135 [-0.0258; -0.0014] | 0.503 |
| LightGBM (l2) | 0.00890 | 0.00636 | -0.0027 [-0.0124; 0.0063] | 0.512 |

Tempo do horizonte: 169 s.

## Horizonte 5 dia(s) útil(eis) — `target_up_5d`

- Dataset: 4833 dias (51.4% de alta no total). Teste: 3727 dias (2012-01-02 a 2026-11-18, 53.3% de alta). 60 re-treinos; treino de 1101 a 4795 linhas (expansiva) e 1101 a 1250 (rolante). Purge aplicado: 5–5 linhas (esperado 5); folds com sobreposição de alvo: 0.
- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): 4/100 → 19, 4/400 → 19, 8/100 → 20, 8/400 → 2; rodadas min/mediana/máx = 10/44/210. Logística, C escolhido: {1e-05: 27, 0.001: 13, 0.0001: 10, 0.01: 5, 1.0: 3, 0.1: 2}.

### Classificação, janela expansiva (IC95 entre colchetes)

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.461 [0.423; 0.499] | 0.2510 [0.2498; 0.2523] | 0.6952 [0.6927; 0.6978] |
| (b) random walk | 0.498 [0.468; 0.530] | 0.486 [0.457; 0.517] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.475 [0.443; 0.506] | 0.2512 [0.2499; 0.2526] | 0.6955 [0.6929; 0.6983] |
| (c) momentum 5d | 0.500 [0.471; 0.525] | 0.498 [0.470; 0.523] | 0.463 [0.431; 0.499] | 0.2513 [0.2500; 0.2525] | 0.6958 [0.6932; 0.6983] |
| (d) logística | 0.516 [0.487; 0.546] | 0.505 [0.479; 0.534] | 0.490 [0.456; 0.524] | 0.2545 [0.2507; 0.2583] | 0.7026 [0.6948; 0.7105] |
| LightGBM | 0.480 [0.452; 0.509] | 0.475 [0.449; 0.502] | 0.474 [0.444; 0.505] | 0.2539 [0.2509; 0.2567] | 0.7011 [0.6950; 0.7068] |

Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.

### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)

| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |
|---|---|---|---|---|---|---|---|
| log_loss | (b) random walk (melhor baseline) | 0.69315 | 0.70110 | -0.00795 [-0.01424; -0.00194] | 0.996 | -2.81 | 0.998 |
| log_loss | (a) taxa base | 0.69522 | 0.70110 | -0.00589 [-0.01217; -0.00004] | 0.976 | -2.06 | 0.980 |
| log_loss | (d) logística | 0.70263 | 0.70110 | +0.00153 [-0.00408; +0.00746] | 0.304 | +0.58 | 0.283 |
| brier | (b) random walk (melhor baseline) | 0.25000 | 0.25389 | -0.00389 [-0.00699; -0.00091] | 0.996 | -2.79 | 0.997 |
| brier | (a) taxa base | 0.25103 | 0.25389 | -0.00286 [-0.00595; +0.00003] | 0.973 | -2.03 | 0.979 |
| brier | (d) logística | 0.25449 | 0.25389 | +0.00060 [-0.00211; +0.00349] | 0.336 | +0.47 | 0.321 |

**Veredito h=5: o LightGBM NÃO bate o melhor baseline** — melhor baseline por log loss = (b) random walk (diferença -0.00795, IC95 [-0.01424; -0.00194], DM p=0.998); por Brier = (b) random walk (diferença -0.00389, IC95 [-0.00699; -0.00091], DM p=0.997).

### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva

| modelo | retorno a.a. @0bps | retorno a.a. @3bps | retorno a.a. @5bps | Sharpe @3bps [IC95] | giro/ano | % dias comprado em USD |
|---|---|---|---|---|---|---|
| buy-and-hold USD | 7.8% | 7.8% | 7.8% | 0.55 [0.05; 1.06] | 0 | 100% |
| (a) taxa base | -2.4% | -2.4% | -2.4% | -0.17 [-0.70; 0.37] | 0.5 | 68.1% |
| (b) random walk | 0.0% | 0.0% | 0.0% | 0.00 [0.00; 0.00] | 0.0 | 0.0% |
| (c) momentum 1d | -0.7% | -2.1% | -3.1% | -0.32 [-0.83; 0.16] | 49.1 | 50.8% |
| (c) momentum 5d | 0.6% | -0.9% | -1.9% | -0.08 [-0.65; 0.42] | 50.4 | 53.2% |
| (d) logística | 3.0% | 2.9% | 2.8% | 0.21 [-0.31; 0.74] | 5.9 | 66.0% |
| LightGBM | -3.9% | -4.3% | -4.6% | -0.32 [-0.89; 0.21] | 14.8 | 57.3% |

### Sensibilidade: janela rolante de 5 anos

| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |
|---|---|---|---|---|---|
| (a) taxa base | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.467 [0.432; 0.504] | 0.2508 [0.2484; 0.2532] | 0.6949 [0.6899; 0.6996] |
| (b) random walk | 0.511 [0.479; 0.544] | 0.492 [0.466; 0.520] | 0.500 [0.500; 0.500] | 0.2500 [0.2500; 0.2500] | 0.6931 [0.6931; 0.6931] |
| (c) momentum 1d | 0.501 [0.485; 0.517] | 0.501 [0.483; 0.516] | 0.474 [0.441; 0.509] | 0.2511 [0.2485; 0.2535] | 0.6954 [0.6901; 0.7003] |
| (c) momentum 5d | 0.500 [0.472; 0.525] | 0.498 [0.470; 0.524] | 0.458 [0.426; 0.496] | 0.2517 [0.2488; 0.2541] | 0.6965 [0.6908; 0.7014] |
| (d) logística | 0.509 [0.479; 0.542] | 0.491 [0.466; 0.518] | 0.475 [0.442; 0.512] | 0.2535 [0.2497; 0.2573] | 0.7004 [0.6925; 0.7081] |
| LightGBM | 0.505 [0.479; 0.533] | 0.490 [0.468; 0.515] | 0.480 [0.449; 0.513] | 0.2535 [0.2502; 0.2567] | 0.7004 [0.6937; 0.7068] |

Rolante: o LightGBM não bate o melhor baseline — melhor baseline por log loss = (b) random walk (diferença -0.00729, IC95 [-0.01422; -0.00062], DM p=0.988); por Brier = (b) random walk (diferença -0.00353, IC95 [-0.00692; -0.00024], DM p=0.987).

### Por regime (janela expansiva)

| modelo | regime | n | % alta | AUC | log loss | acurácia |
|---|---|---|---|---|---|---|
| (a) taxa base | 2015 (crise fiscal) | 249 | 59.0% | 0.432 | 0.6953 | 0.434 |
| (a) taxa base | 2020 (covid) | 250 | 61.2% | 0.346 | 0.6887 | 0.612 |
| (a) taxa base | 2022-2026 | 1223 | 49.6% | 0.424 | 0.6946 | 0.496 |
| (c) momentum 1d | 2015 (crise fiscal) | 249 | 59.0% | 0.486 | 0.6934 | 0.534 |
| (c) momentum 1d | 2020 (covid) | 250 | 61.2% | 0.414 | 0.6882 | 0.520 |
| (c) momentum 1d | 2022-2026 | 1223 | 49.6% | 0.453 | 0.6958 | 0.478 |
| (d) logística | 2015 (crise fiscal) | 249 | 59.0% | 0.401 | 0.7263 | 0.590 |
| (d) logística | 2020 (covid) | 250 | 61.2% | 0.332 | 0.7028 | 0.612 |
| (d) logística | 2022-2026 | 1223 | 49.6% | 0.465 | 0.7048 | 0.488 |
| LightGBM | 2015 (crise fiscal) | 249 | 59.0% | 0.334 | 0.7053 | 0.586 |
| LightGBM | 2020 (covid) | 250 | 61.2% | 0.372 | 0.6941 | 0.616 |
| LightGBM | 2022-2026 | 1223 | 49.6% | 0.421 | 0.7041 | 0.451 |

### AUC por ano (janela expansiva)

| modelo | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) taxa base | 0.43 | 0.47 | 0.49 | 0.43 | 0.47 | 0.39 | 0.40 | 0.48 | 0.35 | 0.38 | 0.34 | 0.45 | 0.46 | 0.39 | 0.37 |
| (c) momentum 1d | 0.45 | 0.51 | 0.46 | 0.49 | 0.45 | 0.43 | 0.46 | 0.54 | 0.41 | 0.47 | 0.38 | 0.46 | 0.45 | 0.43 | 0.39 |
| (d) logística | 0.32 | 0.49 | 0.64 | 0.40 | 0.49 | 0.52 | 0.39 | 0.44 | 0.33 | 0.36 | 0.35 | 0.49 | 0.45 | 0.39 | 0.40 |
| LightGBM | 0.33 | 0.44 | 0.58 | 0.33 | 0.48 | 0.44 | 0.46 | 0.45 | 0.37 | 0.47 | 0.41 | 0.43 | 0.44 | 0.32 | 0.48 |

### Sanidade: alvo de treino embaralhado (rótulos reais no teste)

| modelo | ROC AUC [IC95] | log loss |
|---|---|---|
| (d) logística | 0.489 [0.455; 0.525] | 0.6941 |
| LightGBM | 0.509 [0.479; 0.539] | 0.6992 |

### Importância das features (LightGBM, janela expansiva) — top 10 por gain

| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |
|---|---|---|---|
| `real_rate_exante` | 10.5% | +0.00024 | +0.0004 |
| `focus_fx_eoy_gap` | 10.1% | -0.00130 | -0.0106 |
| `dgs10` | 8.8% | -0.00032 | -0.0039 |
| `fx_spread_bps` | 8.6% | +0.00029 | +0.0021 |
| `focus_ipca_eoy_median` | 7.2% | -0.00017 | -0.0004 |
| `ipca_12m_pct` | 6.1% | -0.00140 | -0.0081 |
| `us_slope_10y_2y` | 5.3% | +0.00002 | -0.0001 |
| `dtwexbgs_ret_5obs` | 4.3% | -0.00067 | -0.0017 |
| `ipca_mom_pct` | 3.9% | -0.00101 | -0.0043 |
| `diff_selic_dgs2` | 3.4% | -0.00019 | -0.0016 |

Top 5 por permutação (Δ log loss): `fx_dist_ma63` (+0.00066), `ewz_ret_5d` (+0.00059), `fx_vol_21d` (+0.00030), `fx_spread_bps` (+0.00029), `real_rate_exante` (+0.00024).

### Secundário: regressão de `target_ret_5d` (janela expansiva, n=3727)

| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |
|---|---|---|---|---|
| (a) taxa base | 0.02021 | 0.01519 | 0.0019 [-0.0063; 0.0108] | 0.527 |
| (b) random walk | 0.02023 | 0.01520 | 0.0000 [0.0000; 0.0000] | — |
| (c) momentum 1d | 0.02023 | 0.01519 | 0.0002 [-0.0084; 0.0093] | 0.523 |
| (c) momentum 5d | 0.02023 | 0.01520 | 0.0005 [-0.0085; 0.0096] | 0.521 |
| (d) ridge | 0.02084 | 0.01567 | -0.0608 [-0.1075; -0.0189] | 0.498 |
| LightGBM (l2) | 0.02074 | 0.01560 | -0.0507 [-0.0858; -0.0171] | 0.510 |

Tempo do horizonte: 165 s.

## Conclusão

- **h=1:** LightGBM com AUC 0.511 [0.492; 0.530]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00110, IC95 [-0.00364; +0.00142], DM p=0.811); por Brier = (b) random walk (diferença -0.00055, IC95 [-0.00181; +0.00070], DM p=0.813))
- **h=5:** LightGBM com AUC 0.474 [0.444; 0.505]. Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com ausência de previsibilidade útil da direção nesse horizonte com estas features. (melhor baseline por log loss = (b) random walk (diferença -0.00795, IC95 [-0.01424; -0.00194], DM p=0.998); por Brier = (b) random walk (diferença -0.00389, IC95 [-0.00699; -0.00091], DM p=0.997))

Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread real de execução e assume execução na PTAX.
