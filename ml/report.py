"""Markdown report (PT-BR) from the backtest metrics dict."""

from __future__ import annotations

from pathlib import Path

MODEL_LABEL = {
    "base_rate": "(a) taxa base", "random_walk": "(b) random walk", "momentum_1d": "(c) momentum 1d",
    "momentum_5d": "(c) momentum 5d", "logistic": "(d) logística", "lightgbm": "LightGBM",
    "ridge": "(d) ridge", "lightgbm_reg": "LightGBM (l2)",
}


def _f(x: float, d: int = 3) -> str:
    return "—" if x is None or x != x else f"{x:.{d}f}"


def _ci(v: float, c: tuple, d: int = 3) -> str:
    return f"{_f(v, d)} [{_f(c[0], d)}; {_f(c[1], d)}]"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _cls_table(m: dict, cost: str) -> list[str]:
    rows = ["| modelo | acurácia | acur. balanceada | ROC AUC | Brier | log loss |", "|---|---|---|---|---|---|"]
    for name, v in m["models"].items():
        c = v["ci95"]
        rows.append(f"| {MODEL_LABEL.get(name, name)} | {_ci(v['accuracy'], c['accuracy'])} | "
                    f"{_ci(v['balanced_accuracy'], c['balanced_accuracy'])} | {_ci(v['roc_auc'], c['roc_auc'])} | "
                    f"{_ci(v['brier'], c['brier'], 4)} | {_ci(v['log_loss'], c['log_loss'], 4)} |")
    return rows


def _strategy_table(m: dict, cost: str, grid: list[float]) -> list[str]:
    hdr = " | ".join(f"retorno a.a. @{g:g}bps" for g in grid)
    rows = [f"| modelo | {hdr} | Sharpe @{cost} [IC95] | giro/ano | % dias comprado em USD |",
            "|---|" + "---|" * len(grid) + "---|---|---|"]
    bh = m["buy_and_hold_usd"]
    rows.append(f"| buy-and-hold USD | " + " | ".join(_pct(bh["ann_return"]) for _ in grid) +
                f" | {_ci(bh['sharpe'], bh['sharpe_ci95'], 2)} | 0 | 100% |")
    for name, v in m["models"].items():
        s = v["strategy"]
        main = s[cost]
        rows.append(f"| {MODEL_LABEL.get(name, name)} | " + " | ".join(_pct(s[f'{g:g}bps']['ann_return']) for g in grid)
                    + f" | {_ci(main['sharpe'], main['sharpe_ci95'], 2)} | {main['turnover_per_year']:.1f} | "
                      f"{_pct(main['share_long'])} |")
    return rows


def _verdict(r: dict) -> tuple[bool, str]:
    vb = r["windows"]["expanding"]["vs_baselines"]
    best_ll = next(k for k, v in vb["log_loss"].items() if v["is_best_baseline"])
    best_br = next(k for k, v in vb["brier"].items() if v["is_best_baseline"])
    ll, br = vb["log_loss"][best_ll], vb["brier"][best_br]
    wins = ll["diff_ci95"][0] > 0 and ll["p_value_one_sided"] < 0.05 and br["diff_ci95"][0] > 0
    txt = (f"melhor baseline por log loss = {MODEL_LABEL[best_ll]} (diferença {ll['mean_diff']:+.5f}, IC95 "
           f"[{ll['diff_ci95'][0]:+.5f}; {ll['diff_ci95'][1]:+.5f}], DM p={ll['p_value_one_sided']:.3f}); por Brier = "
           f"{MODEL_LABEL[best_br]} (diferença {br['mean_diff']:+.5f}, IC95 [{br['diff_ci95'][0]:+.5f}; "
           f"{br['diff_ci95'][1]:+.5f}], DM p={br['p_value_one_sided']:.3f})")
    return wins, txt


def write_report(out: dict, results_dir: Path) -> Path:
    """Write ml/results/backtest_<date>.md and return its path."""
    cfg, ex = out["config"], out["extract"]
    cost = f"{cfg['cost_bps']:g}bps"
    L = [f"# Backtest walk-forward — {out['run_date']}", "",
         f"- Extrato: `{ex.get('dated_file')}` de `{ex.get('source')}` ({ex.get('rows')} linhas, "
         f"{ex.get('min_date')} a {ex.get('max_date')}, sha256 `{str(ex.get('sha256'))[:12]}`), extraído em "
         f"{ex.get('extracted_at_utc')}",
         f"- Dados: `is_complete` e alvo não nulo, a partir de {cfg['data_start']}. Teste fora da amostra a partir de "
         f"{cfg['test_start']}. Re-treino `{cfg['refit_freq']}` ({ {'QS': 'trimestral', 'MS': 'mensal'}.get(cfg['refit_freq'], 'personalizado')}), janela expansiva (principal) e rolante "
         f"de {cfg['rolling_years']} anos (sensibilidade). Purge: só entram no treino linhas com `target_date` < 1º dia "
         "do teste (descarta as h últimas linhas).",
         f"- Tuning: só dentro do treino, em {cfg['inner_val_years']} blocos anuais de validação temporal com purge. "
         f"IC95: bootstrap em blocos circulares de {cfg['block_len']} dias úteis, {cfg['n_boot']} réplicas, pareado "
         f"entre modelos. Custo: {cfg['cost_bps']:g} bps por unidade de mudança de posição. Semente {cfg['seed']}.",
         ("- Excluídas além do padrão: " + ", ".join(f"`{x}`" for x in cfg["exclude_extra"]) + "\n"
          if cfg.get("exclude_extra") else "") +
         f"- {len(cfg['features'])} features (descobertas das colunas do gold): " + ", ".join(f"`{f}`" for f in cfg["features"]),
         f"- Versões: " + ", ".join(f"{k} {v}" for k, v in out["versions"].items()) +
         f". Tempo total: {out['seconds_total']:.0f} s.", ""]
    if out.get("notes"):
        L += ["## Ressalvas", ""] + [f"- {n}" for n in out["notes"]] + [""]
    for h, r in out["horizons"].items():
        e = r["windows"]["expanding"]
        m = e["metrics"]
        fs = e["folds"]
        cb = r["class_balance"]
        wins, vtxt = _verdict(r)
        L += [f"## Horizonte {h} dia(s) útil(eis) — `target_up_{h}d`", "",
              f"- Dataset: {r['n_dataset']} dias ({cb['share_up']:.1%} de alta no total). Teste: {m['n_test']} dias "
              f"({m['test_first']} a {m['test_last']}, {m['share_up_test']:.1%} de alta). {fs['n_folds']} re-treinos; "
              f"treino de {fs['n_train_min']} a {fs['n_train_max']} linhas (expansiva) e "
              f"{r['windows']['rolling']['folds']['n_train_min']} a {r['windows']['rolling']['folds']['n_train_max']} "
              f"(rolante). Purge aplicado: {fs['purge_rows_min']}–{fs['purge_rows_max']} linhas (esperado {h}); "
              f"folds com sobreposição de alvo: {len(fs['folds_with_target_overlap'])}.",
              f"- LightGBM escolhido (num_leaves/min_data_in_leaf → nº de folds): "
              + ", ".join(f"{int(d['num_leaves'])}/{int(d['min_data_in_leaf'])} → {d['folds']}"
                          for d in r["lgbm_chosen_params"])
              + f"; rodadas min/mediana/máx = {r['lgbm_rounds']['min']}/{r['lgbm_rounds']['median']:.0f}/"
                f"{r['lgbm_rounds']['max']}. Logística, C escolhido: {r['logistic_C']}.", "",
              "### Classificação, janela expansiva (IC95 entre colchetes)", ""] + _cls_table(m, cost) + [
              "", "Notas: AUC calculada no teste empilhado de todos os folds. Para (a) a probabilidade é constante dentro "
              "de cada fold, então a AUC dela só reflete a deriva da taxa base entre folds (não é habilidade); para (b) "
              "ela é 0,5 por construção. A acurácia de (a) e (b) é a da classe majoritária do treino.", ""]
        L += ["### LightGBM vs baselines (diferença de perda = baseline − LightGBM; > 0 favorece o LightGBM)", "",
              "| perda | referência | perda ref. | perda LGBM | diferença [IC95 bootstrap] | p bootstrap | DM (HLN) | p DM |",
              "|---|---|---|---|---|---|---|---|"]
        for loss, d in e["vs_baselines"].items():
            for ref, v in d.items():
                star = " (melhor baseline)" if v["is_best_baseline"] else ""
                L.append(f"| {loss} | {MODEL_LABEL[ref]}{star} | {v['baseline_loss']:.5f} | {v['model_loss']:.5f} | "
                         f"{v['mean_diff']:+.5f} [{v['diff_ci95'][0]:+.5f}; {v['diff_ci95'][1]:+.5f}] | "
                         f"{v['bootstrap_p_one_sided']:.3f} | {v['dm_stat']:+.2f} | {v['p_value_one_sided']:.3f} |")
        L += ["", f"**Veredito h={h}: o LightGBM {'BATE' if wins else 'NÃO bate'} o melhor baseline** — {vtxt}.", ""]
        L += [f"### Estratégia long/short no sinal (sem alavancagem, sem carry), janela expansiva", ""] + \
            _strategy_table(m, cost, cfg["cost_grid_bps"]) + [""]
        ro = r["windows"]["rolling"]
        L += [f"### Sensibilidade: janela rolante de {cfg['rolling_years']} anos", ""] + _cls_table(ro["metrics"], cost)
        rwins, rtxt = _verdict({"windows": {"expanding": ro}})
        L += ["", f"Rolante: o LightGBM {'bate' if rwins else 'não bate'} o melhor baseline — {rtxt}.", ""]
        L += ["### Por regime (janela expansiva)", "", "| modelo | regime | n | % alta | AUC | log loss | acurácia |",
              "|---|---|---|---|---|---|---|"]
        for mdl, regs in r["by_period"]["by_regime"].items():
            for reg, s in regs.items():
                L.append(f"| {MODEL_LABEL[mdl]} | {reg} | {s['n']} | {s['share_up']:.1%} | {s['roc_auc']:.3f} | "
                         f"{s['log_loss']:.4f} | {s['accuracy']:.3f} |")
        years = sorted({y for v in r["by_period"]["by_year"].values() for y in v})
        L += ["", "### AUC por ano (janela expansiva)", "",
              "| modelo | " + " | ".join(str(y) for y in years) + " |", "|---|" + "---|" * len(years)]
        for mdl, by in r["by_period"]["by_year"].items():
            L.append(f"| {MODEL_LABEL[mdl]} | " + " | ".join(_f(by[y]["roc_auc"], 2) if y in by else "—" for y in years) + " |")
        L += ["", "### Sanidade: alvo de treino embaralhado (rótulos reais no teste)", "",
              "| modelo | ROC AUC [IC95] | log loss |", "|---|---|---|"]
        for mdl, s in r["sanity_shuffled_target"].items():
            L.append(f"| {MODEL_LABEL[mdl]} | {_ci(s['roc_auc'], s['roc_auc_ci95'])} | {s['log_loss']:.4f} |")
        L += ["", "### Importância das features (LightGBM, janela expansiva) — top 10 por gain", "",
              "| feature | gain (% médio nos folds) | permutação: Δ log loss no teste | permutação: queda de AUC |",
              "|---|---|---|---|"]
        for d in r["importance"][:10]:
            L.append(f"| `{d['feature']}` | {d['gain_share']:.1%} | {d['perm_logloss_increase']:+.5f} | "
                     f"{d['perm_auc_drop']:+.4f} |")
        top_perm = sorted(r["importance"], key=lambda d: d["perm_logloss_increase"], reverse=True)[:5]
        L += ["", "Top 5 por permutação (Δ log loss): " + ", ".join(
            f"`{d['feature']}` ({d['perm_logloss_increase']:+.5f})" for d in top_perm) + ".", ""]
        rg = r["regression"]
        L += [f"### Secundário: regressão de `target_ret_{h}d` (janela expansiva, n={rg['n_test']})", "",
              "| modelo | RMSE | MAE | R² fora da amostra vs zero [IC95] | acerto de sinal |", "|---|---|---|---|---|"]
        for mdl, s in rg["models"].items():
            L.append(f"| {MODEL_LABEL[mdl]} | {s['rmse']:.5f} | {s['mae']:.5f} | "
                     f"{_ci(s['r2_oos_vs_zero'], s['r2_oos_ci95'], 4)} | {_f(s['sign_hit_rate'])} |")
        L += ["", f"Tempo do horizonte: {r['seconds']:.0f} s.", ""]
    L += ["## Conclusão", ""]
    for h, r in out["horizons"].items():
        wins, vtxt = _verdict(r)
        lg = r["windows"]["expanding"]["metrics"]["models"]["lightgbm"]
        L.append(f"- **h={h}:** LightGBM com AUC {_ci(lg['roc_auc'], lg['ci95']['roc_auc'])}. "
                 + ("Supera o melhor baseline com significância." if wins else
                    "Não há evidência estatística de que supere o melhor baseline; o resultado é compatível com "
                    "ausência de previsibilidade útil da direção nesse horizonte com estas features.") + f" ({vtxt})")
    L += ["", "Leitura: câmbio é próximo de um passeio aleatório nesses horizontes; um modelo que não bate o baseline é "
          "o resultado esperado e válido. A estratégia ignora o carry (diferencial de juros, grande no BRL), o spread "
          "real de execução e assume execução na PTAX.", ""]
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"backtest_{out['run_date']}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    """Re-render a report from a metrics JSON, optionally adding notes (caveats)."""
    import argparse
    import json
    from ml.config import RESULTS_DIR
    ap = argparse.ArgumentParser(description="Render ml/results/backtest_<date>.md from a metrics JSON")
    ap.add_argument("metrics_json", type=Path)
    ap.add_argument("--note", action="append", default=[], help="caveat to print in the report (repeatable)")
    args = ap.parse_args(argv)
    out = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    out["notes"] = list(out.get("notes", [])) + args.note
    args.metrics_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(write_report(out, RESULTS_DIR))


if __name__ == "__main__":
    main()
