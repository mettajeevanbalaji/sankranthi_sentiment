"""Settings and secure key loading. The API key is read from the environment only."""
import os

from dotenv import load_dotenv

STATES = ["Andhra Pradesh", "Telangana", "Tamil Nadu", "Kerala", "Karnataka"]
DEFAULT_MODEL = "gemini-3.8-flash"


class ConfigError(Exception):
    """Raised when required settings are missing."""


def get_api_key() -> str:
    load_dotenv()  # reads a local .env file if present (never commit it)
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ConfigError(
            "No API key found. Copy .env.example to .env and set GOOGLE_API_KEY, "
            "or run with --demo to try the app without a key."
        )
    return key


def get_model_name() -> str:
    # Load .env before reading the model so the documented override is honored.
    load_dotenv()
    configured_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    # Gemini 2.0 Flash is retired; avoid recurring 404s from a stale override.
    if configured_model == "gemini-2.0-flash":
        return DEFAULT_MODEL
    return configured_model
