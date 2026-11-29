"""Evaluate the LLM news classifier against the hand-labeled golden set.

    .venv/Scripts/python.exe eval/evaluate_llm.py [--golden eval/golden_set.csv] [--max-calls 5] [--dry-run]

Runs `enrichment` (Gemini only, no Ollama fallback, so one model is measured) on the golden set,
reusing the shared response cache: a second run with the same model + prompt makes 0 requests.
Labels are NOT written to DuckDB (the evaluation must not touch `enrichment.news_labels`).
Writes eval/results/llm_eval_<prompt_version>.md and .json (metrics + per-item predictions).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enrichment.cache import LabelCache, text_hash  # noqa: E402
from enrichment.classifier import NewsClassifier, load_prompt  # noqa: E402
from enrichment.classify_news import build_slots, parse_args as cli_args  # noqa: E402
from enrichment.config import Settings  # noqa: E402
from enrichment.schema import NewsItem  # noqa: E402

logger = logging.getLogger("eval.evaluate_llm")

DIRECTIONS = ["fortalece_real", "enfraquece_real", "neutro"]
TOPICS = ["politica_monetaria_br", "fiscal_br", "politica_br", "fed_eua", "macro_global", "commodities",
          "fluxo_cambial", "outro"]
REL_BINS = ["baixa", "media", "alta"]
HORIZONS = ["curto", "medio", "longo", "none"]
CONF_BINS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0001)]


# ------------------------------------------------------------------ metrics (no sklearn)
def relevance_bin(x: float) -> str:
    """Same cut points as the golden set: baixa < 0.3 <= media <= 0.6 < alta."""
    return "baixa" if x < 0.3 else ("alta" if x > 0.6 else "media")


def accuracy(gold: list[str], pred: list[str]) -> float:
    return sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else math.nan


def f1_macro(gold: list[str], pred: list[str], labels: Iterable[str]) -> tuple[float, dict[str, dict[str, float]]]:
    """Macro F1 over the classes present in gold or pred; also returns per-class P/R/F1/support."""
    per: dict[str, dict[str, float]] = {}
    for c in labels:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    macro = sum(v["f1"] for v in per.values()) / len(per) if per else math.nan
    return macro, per


def confusion(gold: list[str], pred: list[str], labels: list[str]) -> list[list[int]]:
    """rows = gold, cols = pred."""
    idx = {c: i for i, c in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1
    return m


def field_report(gold: list[str], pred: list[str], labels: list[str]) -> dict[str, Any]:
    macro, per = f1_macro(gold, pred, labels)
    return {"n": len(gold), "accuracy": accuracy(gold, pred), "f1_macro": macro, "per_class": per,
            "labels": labels, "confusion": confusion(gold, pred, labels)}


def calibration(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Direction accuracy per confidence bucket (relevant items only)."""
    out = []
    for lo, hi in CONF_BINS:
        sel = [r for r in rows if lo <= r["pred_confidence"] < hi]
        out.append({"bin": f"[{lo:.2f}, {min(hi, 1):.2f}{']' if hi > 1 else ')'}", "n": len(sel),
                    "mean_confidence": sum(r["pred_confidence"] for r in sel) / len(sel) if sel else math.nan,
                    "direction_accuracy": accuracy([r["direction_brl"] for r in sel],
                                                   [r["pred_direction_brl"] for r in sel])})
    return out


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """All metrics from rows that hold gold fields + pred_* fields."""
    relevant = [r for r in rows if r["relevance_bin"] != "baixa"]
    with_h = [r for r in rows if r["horizon"]]
    noise = [r for r in rows if r["relevance_bin"] == "baixa"]
    return {
        "n_items": len(rows),
        "direction_brl_relevant": field_report([r["direction_brl"] for r in relevant],
                                               [r["pred_direction_brl"] for r in relevant], DIRECTIONS),
        "direction_brl_all": field_report([r["direction_brl"] for r in rows],
                                          [r["pred_direction_brl"] for r in rows], DIRECTIONS),
        "topic": field_report([r["topic"] for r in rows], [r["pred_topic"] for r in rows], TOPICS),
        "relevance_bin": field_report([r["relevance_bin"] for r in rows],
                                      [relevance_bin(r["pred_relevance"]) for r in rows], REL_BINS),
        "horizon": field_report([r["horizon"] for r in with_h], [r["pred_horizon"] or "none" for r in with_h],
                                HORIZONS),
        "calibration_direction_relevant": calibration(relevant),
        "noise_recall": accuracy(["baixa"] * len(noise), [relevance_bin(r["pred_relevance"]) for r in noise]),
        "numbers_grounded_rate": sum(r["pred_numbers_grounded"] for r in rows) / len(rows) if rows else math.nan,
    }


# ------------------------------------------------------------------ IO
def load_golden(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = [r["news_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicated news_id in the golden set")
    return rows


def to_items(golden: list[dict[str, str]]) -> list[NewsItem]:
    return [NewsItem(news_id=r["news_id"], title=r["title"], description=r["description"] or None,
                     published_at_utc=datetime.fromisoformat(r["published_at_utc"]) if r["published_at_utc"] else None)
            for r in golden]


def classify(items: list[NewsItem], max_calls: int, dry_run: bool) -> tuple[list[Any], dict[str, Any], dict[str, str]]:
    """Run the production classifier (Gemini only, shared cache, no DuckDB write)."""
    cfg = Settings()
    template, prompt_sha = load_prompt(cfg.prompt_path)
    cache = LabelCache(cfg.cache_db)
    slots = build_slots(cfg, cli_args(["--no-fallback"]))
    clf = NewsClassifier(slots, cache, template, prompt_sha, cfg.prompt_version, cfg.batch_size, cfg.max_attempts,
                         cfg.max_resend_rounds, cfg.backoff_base_s, cfg.backoff_max_s)
    hashes = list(dict.fromkeys(text_hash(i.title, i.description) for i in items))
    todo = len(hashes) - len(clf.cached_labels(hashes))
    needed = math.ceil(todo / cfg.batch_size)
    meta = {"model": slots[0].provider.model, "provider": slots[0].provider.name, "prompt_version": cfg.prompt_version,
            "prompt_sha": prompt_sha, "batch_size": str(cfg.batch_size)}
    print(f"Golden set: {len(items)} itens | textos únicos: {len(hashes)} | fora do cache: {todo} "
          f"| requisições estimadas: {needed} (limite --max-calls {max_calls})")
    if dry_run:
        return [], {}, meta
    if needed > max_calls:
        raise SystemExit(f"Estimated {needed} requests > --max-calls {max_calls}; aborting")
    labels = clf.classify(items)
    return labels, clf.stats.as_dict(), meta


def join(golden: list[dict[str, str]], labels: list[Any]) -> list[dict[str, Any]]:
    by_id = {lb.news_id: lb for lb in labels}
    rows = []
    for g in golden:
        lb = by_id.get(g["news_id"])
        if lb is None:
            continue
        rows.append({**g, "pred_relevance": lb.label.relevance, "pred_direction_brl": lb.label.direction_brl,
                     "pred_confidence": lb.label.confidence, "pred_topic": lb.label.topic,
                     "pred_horizon": lb.label.horizon, "pred_rationale": lb.label.rationale,
                     "pred_is_market_recap": getattr(lb.label, "is_market_recap", None),  # v2+; None in v1
                     "pred_numbers_grounded": lb.numbers_grounded, "pred_from_cache": lb.from_cache})
    return rows


# ------------------------------------------------------------------ report
def _pct(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _confusion_md(rep: dict[str, Any]) -> str:
    labels = rep["labels"]
    keep = [i for i, c in enumerate(labels) if any(rep["confusion"][i]) or any(r[i] for r in rep["confusion"])]
    head = "| gabarito \\ LLM | " + " | ".join(labels[i] for i in keep) + " |"
    sep = "|---|" + "---|" * len(keep)
    body = [f"| **{labels[i]}** | " + " | ".join(str(rep["confusion"][i][j]) for j in keep) + " |" for i in keep]
    return "\n".join([head, sep, *body])


def render_md(metrics: dict[str, Any], meta: dict[str, str], stats: dict[str, Any], rows: list[dict[str, Any]],
              n_golden: int) -> str:
    fields = [("direction_brl (só relevantes: gabarito média/alta)", "direction_brl_relevant"),
              ("direction_brl (todos)", "direction_brl_all"), ("topic", "topic"),
              ("relevance_bin", "relevance_bin"), ("horizon (só onde o gabarito tem valor)", "horizon")]
    lines = [
        f"# Avaliação do LLM — {meta['prompt_version']}", "",
        f"- Modelo: `{meta['model']}` ({meta['provider']}), prompt `{meta['prompt_version']}` sha `{meta['prompt_sha']}`, "
        f"lotes de {meta['batch_size']}",
        f"- Gerado em {datetime.now(timezone.utc).isoformat(timespec='seconds')} | golden set: {n_golden} itens, "
        f"avaliados: {metrics['n_items']}",
        f"- Execução: chamadas {stats.get('calls')}, cache hits {stats.get('cache_hits')}, "
        f"tokens {stats.get('total_tokens')}, ids reenviados {stats.get('resent_ids')}, "
        f"parada: {stats.get('stopped_reason')}", "",
        "## Resumo", "", "| campo | n | acurácia | F1 macro |", "|---|---|---|---|",
    ]
    for name, key in fields:
        r = metrics[key]
        lines.append(f"| {name} | {r['n']} | {_pct(r['accuracy'])} | {_pct(r['f1_macro'])} |")
    lines += ["", f"- Ruído detectado (gabarito baixa → LLM relevância < 0,3): {_pct(metrics['noise_recall'])}",
              f"- `numbers_grounded` verdadeiro: {_pct(metrics['numbers_grounded_rate'])}", ""]
    for name, key in fields:
        r = metrics[key]
        lines += [f"## {name}", "", _confusion_md(r), "", "| classe | precisão | recall | F1 | suporte |",
                  "|---|---|---|---|---|"]
        lines += [f"| {c} | {_pct(v['precision'])} | {_pct(v['recall'])} | {_pct(v['f1'])} | {v['support']} |"
                  for c, v in r["per_class"].items()]
        lines.append("")
    lines += ["## Calibração de `confidence` (direção, itens relevantes)", "",
              "| faixa | n | confiança média | acurácia |", "|---|---|---|---|"]
    lines += [f"| {c['bin']} | {c['n']} | {_pct(c['mean_confidence'])} | {_pct(c['direction_accuracy'])} |"
              for c in metrics["calibration_direction_relevant"]]
    wrong = [r for r in rows if r["relevance_bin"] != "baixa" and r["direction_brl"] != r["pred_direction_brl"]]
    lines += ["", f"## Divergências de direção nos relevantes ({len(wrong)})", "",
              "| título | gabarito | LLM (conf.) | justificativa do LLM |", "|---|---|---|---|"]
    lines += [f"| {r['title'][:90]} | {r['direction_brl']} | {r['pred_direction_brl']} ({r['pred_confidence']:.2f}) "
              f"| {r['pred_rationale'][:120]} |" for r in wrong]
    return "\n".join(lines).replace("\r", "") + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Avalia o classificador LLM contra eval/golden_set.csv")
    p.add_argument("--golden", type=Path, default=ROOT / "eval" / "golden_set.csv")
    p.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "results")
    p.add_argument("--max-calls", type=int, default=5, help="abort if more requests would be needed")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    golden = load_golden(args.golden)
    labels, stats, meta = classify(to_items(golden), args.max_calls, args.dry_run)
    if args.dry_run:
        return 0
    rows = join(golden, labels)
    metrics = compute_metrics(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = args.out_dir / f"llm_eval_{meta['prompt_version']}"
    base.with_suffix(".md").write_text(render_md(metrics, meta, stats, rows, len(golden)), encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps({"meta": meta, "stats": stats, "metrics": metrics,
                                                     "predictions": rows}, ensure_ascii=False, indent=1,
                                                    default=str), encoding="utf-8")
    for key in ("direction_brl_relevant", "direction_brl_all", "topic", "relevance_bin", "horizon"):
        r = metrics[key]
        print(f"{key:24s} n={r['n']:3d} acc={_pct(r['accuracy']):>6s} f1_macro={_pct(r['f1_macro']):>6s}")
    print(f"noise_recall={_pct(metrics['noise_recall'])} numbers_grounded={_pct(metrics['numbers_grounded_rate'])}")
    print("calibração:", [(c["bin"], c["n"], _pct(c["direction_accuracy"])) for c in metrics["calibration_direction_relevant"]])
    print(f"Relatório: {base.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
