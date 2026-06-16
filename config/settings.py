"""
Application settings loaded from environment variables.

Uses pydantic-settings to validate and type-check all configuration values.
A singleton `settings` instance is exported for use throughout the app.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Resolve .env relative to the project root (one level above config/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Central configuration for the FarmerCopilot application."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM ---
    anthropic_api_key: str = "your_key_here"
    claude_model: str = "claude-sonnet-4-20250514"

    # --- Twilio ---
    twilio_account_sid: str = "your_sid"
    twilio_auth_token: str = "your_token"
    twilio_whatsapp_number: str = "whatsapp:+14155238886"
    twilio_voice_number: str = "+1800XXXXXXX"

    # --- Bhashini (Translation / TTS / STT) ---
    bhashini_api_key: str = "your_key"
    bhashini_user_id: str = "your_user_id"
    bhashini_base_url: str = "https://dhruva-api.bhashini.gov.in"

    # --- Google Cloud ---
    google_application_credentials: str = "path/to/credentials.json"

    # --- Database ---
    database_url: str = "sqlite+aiosqlite:///./farmercopilot.db"

    # --- Redis & Celery ---
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"

    # --- Development Flags ---
    use_mock_llm: bool = True
    use_mock_redis: bool = True

    # --- Logging & Environment ---
    log_level: str = "INFO"
    app_env: Literal["development", "staging", "production"] = "development"

    # ---- Validators ----

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        """Ensure log_level is a recognised Python log level."""
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got '{v}'")
        return upper

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, v: str) -> str:
        """Basic sanity check on the database URL."""
        if not v or "://" not in v:
            raise ValueError(
                "database_url must be a valid SQLAlchemy connection string "
                "(e.g. sqlite+aiosqlite:///./app.db)"
            )
        return v

    @field_validator("bhashini_base_url")
    @classmethod
    def _validate_bhashini_url(cls, v: str) -> str:
        """Strip trailing slash from Bhashini base URL."""
        return v.rstrip("/")

    # ---- Derived properties ----

    @property
    def is_development(self) -> bool:
        """Return True when running in development mode."""
        return self.app_env == "development"


@lru_cache(maxsize=1)
def _get_settings() -> Settings:
    """Return a cached Settings instance (singleton)."""
    s = Settings()
    logger.info(
        "Settings loaded – env=%s  mock_llm=%s  mock_redis=%s",
        s.app_env,
        s.use_mock_llm,
        s.use_mock_redis,
    )
    return s


settings: Settings = _get_settings()
