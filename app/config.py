"""Centralized, typed application configuration.

All environment-derived config flows through this single Settings object.
Nothing else in the codebase should call os.getenv directly.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"

    database_url: str
    redis_url: str
    chat_memory_ttl_seconds: int = 86_400
    chat_memory_max_turns: int = 20

    qdrant_url: str
    qdrant_collection_name: str = "documents"
    qdrant_vector_size: int = 1536

    llm_provider: LLMProvider = LLMProvider.OPENAI
    openai_api_key: str
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    retrieval_top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor — import this, not Settings() directly."""
    return Settings()  # type: ignore[call-arg]
