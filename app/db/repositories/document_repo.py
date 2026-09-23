"""Data-access layer for Document / DocumentChunk — no business logic here."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document, DocumentChunk


async def create_document(
    session: AsyncSession,
    *,
    filename: str,
    content_type: str,
    chunking_strategy: str,
) -> Document:
    doc = Document(
        filename=filename,
        content_type=content_type,
        chunking_strategy=chunking_strategy,
        status="pending",
    )
    session.add(doc)
    await session.flush()
    return doc


async def get_document_by_id(
    session: AsyncSession, document_id: uuid.UUID
) -> Document | None:
    result = await session.execute(select(Document).where(Document.id == document_id))
    return result.scalar_one_or_none()


async def add_chunks(
    session: AsyncSession, document_id: uuid.UUID, chunks: list[DocumentChunk]
) -> None:
    for chunk in chunks:
        chunk.document_id = document_id
    session.add_all(chunks)
    await session.flush()
