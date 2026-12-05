"""AI provider clients (Google Gemini free tier + local Ollama) with secret-safe errors."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tutor.prompts import (
    RESPONSE_SCHEMA,
    build_system_prompt,
    format_history_for_model,
    validate_ai_response,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
)
_DOTENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_MODEL_FALLBACK_CODES = frozenset({404, 503})


@lru_cache(maxsize=1)
def _load_dotenv_once() -> None:
    """Populate unset environment variables from a local .env file once per process."""
    if not _DOTENV_PATH.is_file():
        return
    for raw_line in _DOTENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class ProviderUnavailable(Exception):
    """Raised when no configured generative AI provider can complete the request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ProviderConfig:
    """Runtime configuration resolved from environment variables."""

    provider: str
    gemini_api_key: str
    gemini_model: str
    ollama_url: str
    ollama_model: str
    timeout_seconds: float

    @classmethod
    def from_env(cls) -> ProviderConfig:
        """Load provider settings safely from process environment variables."""
        _load_dotenv_once()
        provider = os.getenv("AI_PROVIDER", "auto").strip().lower()
        if provider not in ("auto", "gemini", "ollama"):
            provider = "auto"
        try:
            timeout = float(os.getenv("AI_TIMEOUT_SECONDS", "30"))
        except ValueError:
            timeout = 30.0
        raw_gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        if not raw_gemini_model or raw_gemini_model == "gemini-2.5-flash":
            raw_gemini_model = DEFAULT_GEMINI_MODEL
        return cls(
            provider=provider,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=raw_gemini_model,
            ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip(),
            timeout_seconds=max(5.0, min(timeout, 120.0)),
        )

    def active_provider(self) -> str:
        """Return 'gemini' or 'ollama' based on configuration and available credentials."""
        if self.provider in ("gemini", "ollama"):
            return self.provider
        return "gemini" if self.gemini_api_key else "ollama"


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout: float,
    retries: int = 1,
) -> dict[str, Any]:
    """Execute a JSON HTTP POST with bounded retry for transient upstream errors."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    last_exc: Exception | None = None

    for attempt in range(retries + 1):
        req = Request(url, data=body, headers=req_headers)
        try:
            with urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            last_exc = exc
            if exc.code in _TRANSIENT_HTTP_CODES and attempt < retries:
                time.sleep(0.35 * (attempt + 1))
                continue
            raise ProviderUnavailable(
                f"AI provider returned HTTP {exc.code}. Your draft and turn were preserved.",
                status_code=exc.code,
            ) from exc
        except (URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            break

    raise ProviderUnavailable(
        "AI provider is temporarily unavailable. Your draft and turn were preserved."
    ) from last_exc


def _strip_json_fences(text: str) -> str:
    """Remove optional markdown code fences if a model wraps JSON output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _call_gemini(
    system_prompt: str,
    history: list[dict[str, str]],
    config: ProviderConfig,
) -> dict[str, Any]:
    """Invoke Google Gemini generateContent API with structured JSON schema output."""
    if not config.gemini_api_key:
        raise ProviderUnavailable(
            "GEMINI_API_KEY is not configured on the server. Your draft and turn were preserved."
        )

    contents = [
        {
            "role": "model" if entry["role"] == "assistant" else "user",
            "parts": [{"text": entry["content"]}],
        }
        for entry in format_history_for_model(history)
    ]
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    candidates = [config.gemini_model] + [
        m for m in _GEMINI_FALLBACK_MODELS if m != config.gemini_model
    ]
    headers = {"x-goog-api-key": config.gemini_api_key}
    raw_response: dict[str, Any] | None = None
    last_exc: ProviderUnavailable | None = None

    for idx, model_name in enumerate(candidates):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        try:
            raw_response = _post_json(
                url,
                payload,
                headers=headers,
                timeout=config.timeout_seconds,
            )
            break
        except ProviderUnavailable as exc:
            last_exc = exc
            can_fallback = (
                idx + 1 < len(candidates)
                and (exc.status_code is None or exc.status_code in _MODEL_FALLBACK_CODES)
            )
            if not can_fallback:
                raise

    if raw_response is None:
        raise last_exc or ProviderUnavailable(
            "AI provider is temporarily unavailable. Your draft and turn were preserved."
        )

    try:
        text = raw_response["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(_strip_json_fences(text))
        return validate_ai_response(parsed)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:
        raise ProviderUnavailable(
            "AI provider returned an unreadable response. Your draft and turn were preserved."
        ) from exc


def _call_ollama(
    system_prompt: str,
    history: list[dict[str, str]],
    config: ProviderConfig,
) -> dict[str, Any]:
    """Invoke local Ollama /api/chat with strict JSON schema formatting."""
    url = f"{config.ollama_url}/api/chat"
    messages = [{"role": "system", "content": system_prompt}] + format_history_for_model(history)
    payload = {
        "model": config.ollama_model,
        "stream": False,
        "format": RESPONSE_SCHEMA,
        "messages": messages,
        "options": {"temperature": 0, "num_predict": 700},
        "keep_alive": "30m",
    }
    raw_response = _post_json(
        url,
        payload,
        headers={},
        timeout=config.timeout_seconds,
    )
    try:
        content = raw_response["message"]["content"]
        parsed = json.loads(_strip_json_fences(content))
        return validate_ai_response(parsed)
    except (KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
        raise ProviderUnavailable(
            "Local AI returned an unreadable response. Your draft and turn were preserved."
        ) from exc


def evaluate_turn(
    history: list[dict[str, str]],
    problem: dict[str, Any],
    reference: dict[str, Any],
    *,
    next_turn: int,
    hints_used: int,
    clarified: bool,
    config: ProviderConfig | None = None,
) -> dict[str, Any]:
    """Evaluate the learner's turn using the configured generative AI provider."""
    cfg = config or ProviderConfig.from_env()
    system_prompt = build_system_prompt(
        problem,
        reference,
        next_turn=next_turn,
        hints_used=hints_used,
        clarified=clarified,
    )
    if cfg.active_provider() == "gemini":
        return _call_gemini(system_prompt, history, cfg)
    return _call_ollama(system_prompt, history, cfg)


def check_health(config: ProviderConfig | None = None) -> dict[str, Any]:
    """Return non-sensitive AI provider readiness status for the UI status badge."""
    cfg = config or ProviderConfig.from_env()
    if cfg.active_provider() == "gemini":
        ready = bool(cfg.gemini_api_key)
        return {
            "ready": ready,
            "provider": "gemini",
            "model": cfg.gemini_model,
            "message": (
                f"AI ready · Gemini ({cfg.gemini_model})"
                if ready
                else "AI offline · GEMINI_API_KEY missing"
            ),
        }

    try:
        with urlopen(f"{cfg.ollama_url}/api/tags", timeout=1.5) as response:
            models_data = json.load(response).get("models", ())
        ready = any(
            name == cfg.ollama_model or name.startswith(f"{cfg.ollama_model}:")
            for name in (m.get("name", "") for m in models_data)
        )
        return {
            "ready": ready,
            "provider": "ollama",
            "model": cfg.ollama_model,
            "message": (
                f"AI ready · Ollama ({cfg.ollama_model})"
                if ready
                else f"Ollama running · pull {cfg.ollama_model} to start"
            ),
        }
    except Exception:
        return {
            "ready": False,
            "provider": "ollama",
            "model": cfg.ollama_model,
            "message": "AI offline · set GEMINI_API_KEY or start Ollama",
        }
