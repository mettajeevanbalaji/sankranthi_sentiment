"""Gemini model factory (the only module that touches the Gemini client)."""

from __future__ import annotations

from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from .config import Settings
from .exceptions import ConfigError
from .schemas import StateSentiment


def build_structured_llm(settings: Settings) -> Runnable:
    """Create a Gemini chat model that returns validated ``StateSentiment`` objects."""
    try:
        llm = ChatGoogleGenerativeAI(
            model=settings.model,
            google_api_key=settings.api_key,  # SecretStr: not leaked in logs
            temperature=settings.temperature,
            timeout=settings.timeout_seconds,
            max_retries=settings.api_retries,  # retries transient API/network errors
        )
        return llm.with_structured_output(StateSentiment)
    except Exception as exc:  # client construction problems (bad args, missing deps)
        raise ConfigError(f"Could not initialise Gemini model {settings.model!r}: {type(exc).__name__}") from exc
