"""CLI: classify not-yet-labeled news with the LLM and store them in enrichment.news_labels.

    python -m enrichment.classify_news [--limit N] [--since YYYY-MM-DD] [--dry-run]
                                       [--input sample.jsonl] [--include-labeled] [--no-fallback]
                                       [--no-noise-filter]

Exit codes: 0 = done (or nothing to do); 2 = stopped before the end (quota, budget or no provider left) with
articles still without a label. The labels obtained before the stop are saved either way.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from enrichment.cache import LabelCache, text_hash
from enrichment.classifier import NewsClassifier, ProviderSlot, load_prompt
from enrichment.config import Settings
from enrichment.news_source import already_labeled, load_from_db, load_from_jsonl
from enrichment.providers import GeminiProvider, OllamaProvider, ProviderUnavailable
from enrichment.ratelimit import RateLimiter
from enrichment.schema import NewsItem
from enrichment.store import StoredLabel, save_labels

logger = logging.getLogger("enrichment.classify_news")

EXIT_PARTIAL = 2  # stopped before the end with unlabeled articles (the rest is retried on the next run)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Classify news for USD/BRL with an LLM (Gemini free tier, Ollama fallback).")
    p.add_argument("--limit", type=int, default=500, help="max articles to read (default 500)")
    p.add_argument("--since", type=date.fromisoformat, default=None, help="only articles published on/after this UTC date")
    p.add_argument("--dry-run", action="store_true", help="no LLM calls and no writes; show what would be done")
    p.add_argument("--input", type=Path, default=None, help="JSONL file instead of bronze.news")
    p.add_argument("--include-labeled", action="store_true",
                   help="also read articles already in enrichment.news_labels (served by the cache)")
    p.add_argument("--batch-size", type=int, default=None, help="articles per request (default LLM_BATCH_SIZE=25)")
    p.add_argument("--budget", type=int, default=None, help="max Gemini requests per Pacific day (default GEMINI_DAILY_BUDGET)")
    p.add_argument("--no-fallback", action="store_true", help="do not fall back to Ollama")
    p.add_argument("--provider", choices=["gemini", "ollama"], default="gemini", help="first provider of the chain")
    p.add_argument("--no-noise-filter", action="store_true",
                   help="also send titles that enrichment.news_filters marks as noise (Powell homonyms, CDS-PP...)")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def build_slots(cfg: Settings, args: argparse.Namespace) -> list[ProviderSlot]:
    """Provider chain in order (first = primary)."""
    gemini = ProviderSlot(GeminiProvider(cfg.gemini_model, cfg.gemini_timeout_s),
                          RateLimiter(cfg.gemini_rpm), args.budget if args.budget is not None else cfg.gemini_daily_budget)
    ollama = ProviderSlot(OllamaProvider(cfg.ollama_model, cfg.ollama_url, cfg.ollama_timeout_s),
                          RateLimiter(cfg.ollama_rpm), cfg.ollama_daily_budget)
    if args.provider == "ollama":
        return [ollama]
    if args.no_fallback or not cfg.ollama_enabled:
        return [gemini]
    return [gemini, ollama]


def fallback_names(slots: list[ProviderSlot]) -> list[str]:
    """Providers whose stored labels are upgraded by the primary: the fallbacks, only when the primary is usable
    now (otherwise the same articles would be re-read on every run just to be served by the fallback cache)."""
    if len(slots) < 2:
        return []
    try:
        slots[0].provider.check_available()
    except ProviderUnavailable:
        return []
    return [s.provider.name for s in slots[1:] if s.provider.name != slots[0].provider.name]


def read_items(cfg: Settings, args: argparse.Namespace, relabel: list[str] | None = None) -> list[NewsItem]:
    """Articles to classify, without those already labeled with this prompt_version (labels from a provider in
    `relabel` do not count: they are sent to the primary again)."""
    noise_filter = not getattr(args, "no_noise_filter", False)
    if args.input is not None:
        items = load_from_jsonl(args.input, args.limit, args.since, noise_filter=noise_filter)
        if not args.include_labeled and cfg.db_path.exists():
            done = already_labeled(cfg.db_path, [i.news_id for i in items], cfg.prompt_version, relabel or [])
            items = [i for i in items if i.news_id not in done]
        return items
    if not cfg.db_path.exists():
        logger.error("Database %s not found; run the ingestion first or use --input", cfg.db_path)
        return []
    return load_from_db(cfg.db_path, cfg.prompt_version, args.limit, args.since, args.include_labeled,
                        noise_filter=noise_filter, relabel_providers=relabel or [])


def summarize(labels: list[StoredLabel]) -> dict[str, Counter[str]]:
    """Label distribution per field (for the CLI summary)."""
    return {
        "direction_brl": Counter(lb.label.direction_brl for lb in labels),
        "topic": Counter(lb.label.topic for lb in labels),
        "horizon": Counter(str(lb.label.horizon) for lb in labels),
        "relevance": Counter(f"{math.floor(lb.label.relevance * 4) / 4:.2f}+" if lb.label.relevance < 1 else "1.00"
                             for lb in labels),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # accents in the summary on Windows
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)  # keep request URLs/headers out of the log
    cfg = Settings()
    if args.batch_size:
        cfg = Settings(batch_size=args.batch_size)
    template, prompt_sha = load_prompt(cfg.prompt_path)
    cache = LabelCache(cfg.cache_db, read_only=args.dry_run)  # dry-run never creates the SQLite file
    slots = build_slots(cfg, args)
    relabel = [] if args.dry_run else fallback_names(slots)

    items = read_items(cfg, args, relabel)
    print(f"Artigos a classificar: {len(items)} (prompt {cfg.prompt_version}, sha {prompt_sha})")
    if not items:
        return 0

    clf = NewsClassifier(slots, cache, template, prompt_sha, cfg.prompt_version, cfg.batch_size,
                         cfg.max_attempts, cfg.max_resend_rounds, cfg.backoff_base_s, cfg.backoff_max_s)
    if args.dry_run:
        hashes = list(dict.fromkeys(text_hash(i.title, i.description) for i in items))
        hits = clf.cached_labels(hashes)  # read-only peek, no calls
        todo = len(hashes) - len(hits)
        first = slots[0]
        used = cache.calls_today(first.provider.name)
        print(f"[dry-run] textos únicos: {len(hashes)} | no cache: {len(hits)} | a enviar: {todo} "
              f"| requisições estimadas: {math.ceil(todo / cfg.batch_size)} (lotes de {cfg.batch_size})")
        print(f"[dry-run] {first.provider.name} ({first.provider.model}): {used}/{first.daily_budget} "
              f"requisições usadas hoje (dia do Pacífico)")
        return 0

    labels = clf.classify(items)
    inserted = save_labels(cfg.db_path, labels, replace_providers=relabel) if labels else 0
    st = clf.stats
    print(f"Itens: {st.items} | textos únicos: {st.unique_texts} | cache: {st.cache_hits} "
          f"| classificados agora: {st.classified} | sem rótulo: {st.failed}")
    print(f"Chamadas: {st.calls or 0} | tokens entrada/saída/total: {st.prompt_tokens}/{st.output_tokens}/"
          f"{st.total_tokens} | ids reenviados: {st.resent_ids} | ids extras descartados: {st.extra_ids}")
    print(f"Gravados em enrichment.news_labels: {inserted} novos")
    for fld, cnt in summarize(labels).items():
        print(f"  {fld}: {dict(cnt.most_common())}")
    if st.stopped_reason:
        print(f"Parado antes do fim: {st.stopped_reason}")
    if st.failed:
        print(f"Saída {EXIT_PARTIAL}: {st.failed} textos ficaram sem rótulo (serão tentados na próxima execução)")
        return EXIT_PARTIAL
    return 0


if __name__ == "__main__":
    sys.exit(main())
