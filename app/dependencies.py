"""Shared FastAPI dependency providers.

Route handlers depend on these, never on concrete infra clients directly —
keeps api/ thin and services/ swappable + unit-testable.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.session import get_session
from app.llm.base import LLMClient
from app.llm.client import build_llm_client
from app.services.embeddings.base import EmbeddingProvider
from app.services.vectorstore.base import VectorStore

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbSessionDep = Annotated[AsyncSession, Depends(get_session)]


async def get_redis_client(settings: SettingsDep) -> AsyncIterator[Redis]:
    client: Redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        yield client
    finally:
        await client.aclose()


RedisDep = Annotated[Redis, Depends(get_redis_client)]


def get_llm_client(settings: SettingsDep) -> LLMClient:
    return build_llm_client(settings)


LLMClientDep = Annotated[LLMClient, Depends(get_llm_client)]


def get_embedding_provider(settings: SettingsDep) -> EmbeddingProvider:
    from app.services.embeddings.openai_provider import OpenAIEmbeddingProvider

    return OpenAIEmbeddingProvider(settings)


EmbeddingProviderDep = Annotated[EmbeddingProvider, Depends(get_embedding_provider)]


def get_vector_store(settings: SettingsDep) -> VectorStore:
    from app.services.vectorstore.qdrant_store import QdrantStore

    return QdrantStore(settings)


VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
