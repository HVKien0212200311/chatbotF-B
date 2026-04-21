"""
app/config.py — Application Configuration
==========================================

Centralized settings management using pydantic-settings.
Loads configuration from environment variables and .env file.

Responsibilities:
    - Load and validate all environment variables
    - Provide typed access to configuration values
    - Support different environments (dev / staging / production)
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Application environment."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    All settings can be overridden via .env file or environment variables.
    Prefix: none (direct mapping to env var names).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_env: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"

    # ── LLM Provider (OpenAI) ──
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # ── LangSmith Observability ──
    langsmith_tracing: bool = True
    langsmith_api_key: str = ""
    langsmith_project: str = "chatbot-fnb"

    # ── Database (Memory) ──
    database_url: Optional[str] = None

    # ── RAG ──
    qdrant_path: str = "data/qdrant_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Rate Limiter ──
    rate_limit_rpm: int = 60
    rate_limit_burst: int = 10

    # ── Semantic Cache ──
    cache_similarity_threshold: float = 0.92
    cache_max_size: int = 1000
    cache_ttl_seconds: int = 3600

    # ── Redis (for Semantic Cache + Rate Limiter) ──
    redis_url: Optional[str] = None

    # ── Derived Properties ──

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.app_env == Environment.PRODUCTION

    @property
    def use_postgres(self) -> bool:
        """Check if PostgreSQL is configured for memory."""
        return bool(self.database_url)

    @property
    def use_redis(self) -> bool:
        """Check if Redis is configured for cache/rate limiting."""
        return bool(self.redis_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get cached application settings (singleton).

    Returns:
        Settings: The application settings instance.
    """
    return Settings()
