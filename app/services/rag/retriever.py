"""Embeds a (possibly condensed) query and fetches top-k relevant chunks."""

from __future__ import annotations

from app.services.embeddings.base import EmbeddingProvider
from app.services.vectorstore.base import ScoredChunk, VectorStore


async def retrieve_relevant_chunks(
    *,
    query: str,
    embeddings: EmbeddingProvider,
    vector_store: VectorStore,
    top_k: int,
    document_id: str | None = None,
) -> list[ScoredChunk]:
    query_vector = await embeddings.embed_query(query)
    return await vector_store.search(
        query_vector=query_vector, top_k=top_k, document_id=document_id
    )
