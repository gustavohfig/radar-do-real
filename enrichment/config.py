"""Settings of the news enrichment (LLM) step.

Every value can be overridden by an environment variable (or `.env`). Secrets (GEMINI_API_KEY)
are read only by the provider, never stored here, so the settings object is safe to log.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
PROMPTS_DIR: Path = Path(__file__).resolve().parent / "prompts"

load_dotenv(PROJECT_ROOT / ".env")

# Free tier (Google AI Studio, checked 2026-11-27): gemini-3.5-flash-lite is "Stable" and its
# input/output are free on the Standard tier. Google no longer publishes per-model free RPM/RPD
# in the docs (only in the logged-in AI Studio page), so the defaults below are deliberately
# conservative and configurable.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "sim")


@dataclass(frozen=True)
class Settings:
    """Runtime knobs (no secrets)."""

    db_path: Path = field(default_factory=lambda: Path(os.environ.get("RADAR_DB_PATH", DATA_DIR / "radar.duckdb")))
    cache_dir: Path = field(default_factory=lambda: Path(os.environ.get("LLM_CACHE_DIR", DATA_DIR / "llm_cache")))
    prompt_version: str = field(default_factory=lambda: os.environ.get("LLM_PROMPT_VERSION", "classify_v1"))
    gemini_model: str = field(default_factory=lambda: os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    gemini_rpm: int = field(default_factory=lambda: _env_int("GEMINI_RPM", 10))
    gemini_daily_budget: int = field(default_factory=lambda: _env_int("GEMINI_DAILY_BUDGET", 200))
    gemini_timeout_s: float = field(default_factory=lambda: _env_float("GEMINI_TIMEOUT_S", 90.0))
    ollama_enabled: bool = field(default_factory=lambda: _env_bool("LLM_FALLBACK_OLLAMA", True))
    ollama_url: str = field(default_factory=lambda: os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL))
    ollama_rpm: int = field(default_factory=lambda: _env_int("OLLAMA_RPM", 60))
    ollama_daily_budget: int = field(default_factory=lambda: _env_int("OLLAMA_DAILY_BUDGET", 5000))
    ollama_timeout_s: float = field(default_factory=lambda: _env_float("OLLAMA_TIMEOUT_S", 300.0))
    batch_size: int = field(default_factory=lambda: _env_int("LLM_BATCH_SIZE", 25))
    max_attempts: int = field(default_factory=lambda: _env_int("LLM_MAX_ATTEMPTS", 5))
    max_resend_rounds: int = field(default_factory=lambda: _env_int("LLM_MAX_RESEND_ROUNDS", 2))
    backoff_base_s: float = field(default_factory=lambda: _env_float("LLM_BACKOFF_BASE_S", 2.0))
    backoff_max_s: float = field(default_factory=lambda: _env_float("LLM_BACKOFF_MAX_S", 90.0))

    @property
    def cache_db(self) -> Path:
        """SQLite file holding the response cache and the call log (outside DuckDB)."""
        return self.cache_dir / "llm_cache.sqlite"

    @property
    def prompt_path(self) -> Path:
        return PROMPTS_DIR / f"{self.prompt_version}.txt"
