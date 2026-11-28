"""LLM providers behind one interface: Gemini (free tier) and Ollama (local fallback).

A provider only turns (prompt, JSON schema) into raw JSON text + token usage and maps failures
to a small set of exceptions; batching, validation, caching, retries and fallback live in
`enrichment.classifier`. The SDK's own retries are disabled so ours are the only ones.
"""

from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger("enrichment.providers")


# --------------------------------------------------------------------------- errors
class ProviderError(Exception):
    """Base class; `kind` is a short tag stored in the call log."""

    kind = "error"


class RateLimited(ProviderError):
    """Per-minute limit hit (429 that is not a daily quota): wait and retry."""

    kind = "rate_limited"

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class QuotaExhausted(ProviderError):
    """Daily quota (RPD) or free-tier quota is gone: do not retry today, fall back."""

    kind = "quota_exhausted"


class TransientError(ProviderError):
    """5xx, timeout or network error: retry with backoff."""

    kind = "transient"


class EmptyResponse(TransientError):
    """The provider answered without text. Retried at most once (an empty answer is rarely fixed by waiting)."""

    kind = "empty"


class FatalError(ProviderError):
    """Request rejected (400/401/403/404...): retrying will not help."""

    kind = "fatal"


class ProviderUnavailable(ProviderError):
    """Provider not configured (no key) or not running (Ollama down / model not pulled)."""

    kind = "unavailable"


# --------------------------------------------------------------------------- helpers
def redact(text: str, secrets: list[str | None]) -> str:
    """Remove secret values (and `key=` URL params) from a message before logging/raising."""
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return re.sub(r"(?i)([?&]key=)[^&\s'\"]+", r"\1***", text)


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class LLMProvider(ABC):
    """Common interface of every LLM backend."""

    name: str
    model: str

    @abstractmethod
    def check_available(self) -> None:
        """Raise ProviderUnavailable if the provider cannot be used right now."""

    @abstractmethod
    def generate_json(self, prompt: str, schema: dict[str, Any]) -> ProviderResponse:
        """Send one prompt, ask for JSON matching `schema`, return raw text + usage."""


# --------------------------------------------------------------------------- Gemini
_RETRY_DELAY_RE = re.compile(r"^\s*([\d.]+)s\s*$")


def _gemini_error_details(details: Any) -> list[dict[str, Any]]:
    """`error.details` list of a Google API error body (tolerates odd shapes)."""
    if isinstance(details, list) and details:
        details = details[0]
    if not isinstance(details, dict):
        return []
    err = details.get("error", details)
    out = err.get("details") if isinstance(err, dict) else None
    return [d for d in out if isinstance(d, dict)] if isinstance(out, list) else []


def classify_gemini_429(details: Any, message: str) -> ProviderError:
    """Tell a per-minute 429 (retry) from a daily / zero free-tier quota (fall back)."""
    retry_after: float | None = None
    daily = False
    for d in _gemini_error_details(details):
        typ = str(d.get("@type", ""))
        if typ.endswith("RetryInfo"):
            m = _RETRY_DELAY_RE.match(str(d.get("retryDelay", "")))
            if m:
                retry_after = float(m.group(1))
        elif typ.endswith("QuotaFailure"):
            for v in d.get("violations", []) or []:
                qid = str(v.get("quotaId", "")) + str(v.get("quotaMetric", ""))
                if "PerDay" in qid or "per_day" in qid.lower() or str(v.get("quotaValue", "")) == "0":
                    daily = True
    if daily:
        return QuotaExhausted(message)
    return RateLimited(message, retry_after)


class GeminiProvider(LLMProvider):
    """Google Gemini via the official `google-genai` SDK (generate_content + JSON schema)."""

    name = "gemini"

    def __init__(self, model: str, timeout_s: float = 90.0, api_key: str | None = None,
                 client: Any = None) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        self._client = client  # injectable for tests

    def __repr__(self) -> str:  # never show the key
        return f"GeminiProvider(model={self.model!r})"

    def _redact(self, text: str) -> str:
        return redact(text, [self._api_key])

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000), retry_options=None),
            )
        return self._client

    def check_available(self) -> None:
        if not self._api_key and self._client is None:
            raise ProviderUnavailable("GEMINI_API_KEY is not set")

    def _config(self, schema: dict[str, Any]) -> Any:
        from google.genai import types

        cfg: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_json_schema": schema,
            "temperature": 0.0,
        }
        if self.model.startswith("gemini-3"):
            # classification does not need long reasoning; minimal thinking saves tokens/latency
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
        return types.GenerateContentConfig(**cfg)

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> ProviderResponse:
        self.check_available()
        from google.genai import errors

        try:
            resp = self._get_client().models.generate_content(
                model=self.model, contents=prompt, config=self._config(schema))
        except errors.APIError as exc:
            msg = self._redact(f"Gemini API error {exc.code} {exc.status}: {exc.message}")
            if exc.code == 429:
                raise classify_gemini_429(exc.details, msg) from None
            if exc.code is not None and exc.code >= 500:
                raise TransientError(msg) from None
            raise FatalError(msg) from None
        except Exception as exc:  # network / timeout raised by the HTTP stack
            raise TransientError(self._redact(f"Gemini request failed: {type(exc).__name__}: {exc}")) from None
        usage = getattr(resp, "usage_metadata", None)
        text = getattr(resp, "text", None)
        if not text:
            raise EmptyResponse("Gemini returned an empty response")
        return ProviderResponse(
            text=text,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            total_tokens=getattr(usage, "total_token_count", None),
        )


# --------------------------------------------------------------------------- Ollama
class OllamaProvider(LLMProvider):
    """Local Ollama server (`/api/chat` with `format` = JSON schema). No key, no cost."""

    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout_s: float = 300.0,
                 session: requests.Session | None = None) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._session = session or requests.Session()
        self._checked = False

    def __repr__(self) -> str:
        return f"OllamaProvider(model={self.model!r}, url={self.base_url!r})"

    def check_available(self) -> None:
        if self._checked:
            return
        try:
            resp = self._session.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            names = {m.get("name") for m in resp.json().get("models", [])}
        except (requests.RequestException, ValueError) as exc:
            raise ProviderUnavailable(f"Ollama is not reachable at {self.base_url}: {type(exc).__name__}") from None
        if self.model not in names and f"{self.model}:latest" not in names:
            raise ProviderUnavailable(f"Ollama model {self.model!r} is not pulled (run: ollama pull {self.model})")
        self._checked = True

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> ProviderResponse:
        self.check_available()
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            resp = self._session.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout_s)
        except requests.ConnectionError as exc:
            raise ProviderUnavailable(f"Ollama connection failed: {type(exc).__name__}") from None
        except requests.RequestException as exc:
            raise TransientError(f"Ollama request failed: {type(exc).__name__}") from None
        if resp.status_code >= 500:
            raise TransientError(f"Ollama HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise FatalError(f"Ollama HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()
            text = data["message"]["content"]
        except (ValueError, KeyError, TypeError):
            raise TransientError("Ollama returned an unexpected body") from None
        if not text or not str(text).strip():
            raise EmptyResponse("Ollama returned an empty response")
        p, o = data.get("prompt_eval_count"), data.get("eval_count")
        return ProviderResponse(text=text, prompt_tokens=p, output_tokens=o,
                                total_tokens=(p or 0) + (o or 0) if (p is not None or o is not None) else None)
