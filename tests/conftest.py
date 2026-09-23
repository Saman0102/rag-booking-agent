"""Shared pytest fixtures: test DB session, mocked vector store / LLM."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio

from app.schemas.booking import BookingSlots
from app.services.ingestion.chunking import Chunk
from app.services.vectorstore.base import ScoredChunk


class FakeLLMClient:
    def __init__(self) -> None:
        self.completions: list[str] = []
        self.structured_response = BookingSlots()
        self.messages: list[list[dict[str, str]]] = []

    async def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages.append(messages)
        return self.completions.pop(0) if self.completions else "test answer"

    async def complete_structured(
        self, messages: list[dict[str, str]], response_model: type[Any]
    ) -> Any:
        self.messages.append(messages)
        return self.structured_response


class FakeVectorStore:
    def __init__(self) -> None:
        self.chunks: list[ScoredChunk] = []

    async def upsert(
        self,
        *,
        document_id: Any,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> list[str]:
        return [str(uuid4()) for _ in chunks]

    async def search(
        self, *, query_vector: list[float], top_k: int, document_id: str | None = None
    ) -> list[ScoredChunk]:
        return self.chunks[:top_k]


@pytest_asyncio.fixture
async def db_session() -> AsyncIterator[Any]:
    class FakeSession:
        def __init__(self) -> None:
            self.committed = False

        async def commit(self) -> None:
            self.committed = True

    yield FakeSession()


@pytest.fixture
def mock_llm_client():
    return FakeLLMClient()


@pytest.fixture
def mock_vector_store():
    return FakeVectorStore()
