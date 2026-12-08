"""Central configuration, driven entirely by environment variables.

Secrets are read from the environment (optionally a local ``.env`` file) and are
never hard-coded. ``Config.as_dict`` exposes a secret-free summary for health
and diagnostics endpoints.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    """Read an int env var, falling back to ``default`` when invalid."""
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    """Read a float env var, falling back to ``default`` when invalid."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    """Read a boolean env var (1/true/yes are truthy)."""
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


class Config:
    """Flask application configuration."""

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")

    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", "sqlite:///helpdesk.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # --- LLM provider (OpenAI-compatible; swap model/base_url via env) ---
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY", "")
    LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
    LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.2)
    LLM_TIMEOUT = _int("LLM_TIMEOUT", 10)
    LLM_MAX_RETRIES = _int("LLM_MAX_RETRIES", 2)

    # --- Agent behaviour ---
    AGENT_MAX_ITERATIONS = _int("AGENT_MAX_ITERATIONS", 2)
    AGENT_CONFIDENCE_THRESHOLD = _float("AGENT_CONFIDENCE_THRESHOLD", 0.7)
    AGENT_CHECKPOINT_DB = os.getenv("AGENT_CHECKPOINT_DB", "instance/agent_checkpoints.sqlite")
    # Run the agent pipeline in a background thread (the web UI polls for the
    # result). Tests set AGENT_ASYNC=0 to run it inline.
    AGENT_ASYNC = _bool("AGENT_ASYNC", True)

    # --- Rate limiting (per client IP) ---
    RATELIMIT_COMPLAINT = os.getenv("RATELIMIT_COMPLAINT", "20/hour")
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI", "memory://")

    # --- SMTP (optional email notifications; in-app always works) ---
    SMTP_HOST = os.getenv("SMTP_HOST", "")
    SMTP_PORT = _int("SMTP_PORT", 587)
    SMTP_USER = os.getenv("SMTP_USER", "")
    SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM = os.getenv("SMTP_FROM", "helpdesk@example.edu")
    SMTP_USE_TLS = _bool("SMTP_USE_TLS", True)

    @classmethod
    def as_dict(cls) -> dict:
        """Return a secret-free summary for diagnostics."""
        return {
            "llm_provider": cls.LLM_PROVIDER,
            "llm_model": cls.LLM_MODEL,
            "llm_configured": bool(cls.LLM_API_KEY),
            "agent_max_iterations": cls.AGENT_MAX_ITERATIONS,
            "smtp_configured": bool(cls.SMTP_HOST),
        }
