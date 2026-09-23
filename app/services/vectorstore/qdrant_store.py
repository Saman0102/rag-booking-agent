"""Qdrant implementation of VectorStore."""

from __future__ import annotations

import uuid

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import Settings
from app.services.ingestion.chunking import Chunk
from app.services.vectorstore.base import ScoredChunk


class QdrantStore:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncQdrantClient(url=settings.qdrant_url)
        self._collection = settings.qdrant_collection_name
        self._vector_size = settings.qdrant_vector_size

    async def ensure_collection(self) -> None:
        try:
            await self._client.get_collection(self._collection)
            return
        except UnexpectedResponse as error:
            if error.status_code != 404:
                raise

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=qmodels.VectorParams(
                size=self._vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )

    async def upsert(
        self,
        *,
        document_id: uuid.UUID,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> list[str]:
        await self.ensure_collection()

        points: list[qmodels.PointStruct] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            points.append(
                qmodels.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "document_id": str(document_id),
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "token_count": chunk.token_count,
                    },
                )
            )

        if points:
            await self._client.upsert(collection_name=self._collection, points=points)
        return [str(point.id) for point in points]

    async def search(
        self, *, query_vector: list[float], top_k: int, document_id: str | None = None
    ) -> list[ScoredChunk]:
        await self.ensure_collection()

        query_filter: qmodels.Filter | None = None
        if document_id:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchValue(value=document_id),
                    )
                ]
            )

        response = await self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            ScoredChunk(
                text=str((hit.payload or {}).get("text", "")),
                document_id=str((hit.payload or {}).get("document_id", "")),
                chunk_id=str(hit.id),
                score=float(hit.score),
            )
            for hit in response.points
        ]
