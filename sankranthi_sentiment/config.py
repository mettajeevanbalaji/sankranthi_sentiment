"""Configuration loading. Secrets come only from environment variables / .env."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from dotenv import load_dotenv
from pydantic import SecretStr

from .exceptions import ConfigError

DEFAULT_MODEL = "gemini-2.5-flash"
_MODEL_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings. The API key is a SecretStr so it never
    shows up in logs, tracebacks or repr() output."""

    api_key: SecretStr = field(repr=False)
    model: str = DEFAULT_MODEL
    temperature: float = 0.2
    timeout_seconds: int = 60
    api_retries: int = 3  # transient API errors (handled inside the Gemini client)
    parse_retries: int = 3  # malformed / invalid structured output (handled by the chain)
    max_concurrency: int = 3


def _read_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}.")
    return value


def _read_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}.")
    return value


def load_settings(model_override: str | None = None) -> Settings:
    """Build Settings from the environment (and a local .env file if present)."""
    load_dotenv()  # no-op when .env does not exist

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key (https://aistudio.google.com/app/apikey)."
        )

    model = (model_override or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    if not _MODEL_PATTERN.match(model):
        raise ConfigError(f"Invalid model name: {model!r}.")

    return Settings(
        api_key=SecretStr(api_key),
        model=model,
        temperature=_read_float("GEMINI_TEMPERATURE", 0.2, 0.0, 1.0),
        timeout_seconds=_read_int("GEMINI_TIMEOUT_SECONDS", 60, 5, 300),
        api_retries=_read_int("GEMINI_API_RETRIES", 3, 0, 8),
        parse_retries=_read_int("PARSE_RETRIES", 3, 1, 6),
        max_concurrency=_read_int("MAX_CONCURRENCY", 3, 1, 5),
    )
