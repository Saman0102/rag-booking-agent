"""Vector store interface — swap Qdrant/Pinecone/Weaviate/Milvus freely."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

from app.services.ingestion.chunking import Chunk


@dataclass(slots=True)
class ScoredChunk:
    text: str
    document_id: str
    chunk_id: str
    score: float


class VectorStore(Protocol):
    async def upsert(
        self,
        *,
        document_id: uuid.UUID,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> list[str]:
        """Stores vectors + payload, returns the vector ids assigned."""
        ...

    async def search(
        self, *, query_vector: list[float], top_k: int, document_id: str | None = None
    ) -> list[ScoredChunk]: ...
