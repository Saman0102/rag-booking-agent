"""Orchestrates: extract -> chunk -> embed -> store vectors -> save metadata."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.repositories import document_repo
from app.models.document import DocumentChunk
from app.schemas.document import (
    ChunkingStrategyName,
    DocumentStatus,
    DocumentUploadResponse,
)
from app.services.embeddings.base import EmbeddingProvider
from app.services.ingestion.chunking import get_chunking_strategy
from app.services.ingestion.extractors import extract_text
from app.services.vectorstore.base import VectorStore


async def run_ingestion_pipeline(
    *,
    session: AsyncSession,
    embeddings: EmbeddingProvider,
    vector_store: VectorStore,
    file_bytes: bytes,
    filename: str,
    content_type: str,
    chunking_strategy_name: str,
) -> DocumentUploadResponse:
    text = extract_text(file_bytes, content_type)
    if not text.strip():
        raise ValueError("Uploaded file produced no extractable text.")

    strategy = get_chunking_strategy(chunking_strategy_name)
    chunks = strategy.chunk(text)
    if not chunks:
        raise ValueError("No chunks were produced from the uploaded content.")

    vectors = await embeddings.embed_texts([chunk.text for chunk in chunks])
    doc = await document_repo.create_document(
        session,
        filename=filename,
        content_type=content_type,
        chunking_strategy=chunking_strategy_name,
    )

    vector_ids = await vector_store.upsert(
        document_id=doc.id,
        chunks=chunks,
        vectors=vectors,
    )

    db_chunks = [
        DocumentChunk(
            document_id=doc.id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            vector_id=vector_ids[index],
            token_count=chunk.token_count,
        )
        for index, chunk in enumerate(chunks)
    ]
    await document_repo.add_chunks(session, doc.id, db_chunks)

    doc.status = DocumentStatus.COMPLETED.value
    doc.chunk_count = len(chunks)
    await session.commit()

    return DocumentUploadResponse(
        id=doc.id,
        filename=doc.filename,
        content_type=doc.content_type,
        chunking_strategy=ChunkingStrategyName(chunking_strategy_name),
        status=DocumentStatus.COMPLETED,
        chunk_count=doc.chunk_count,
        uploaded_at=doc.created_at,
    )
