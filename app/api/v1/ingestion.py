"""Document ingestion endpoints: upload, chunk, embed, store."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, UploadFile

from app.core.exceptions import NotFoundError
from app.db.repositories import document_repo
from app.dependencies import DbSessionDep, EmbeddingProviderDep, VectorStoreDep
from app.schemas.document import (
    ChunkingStrategyName,
    DocumentStatus,
    DocumentUploadResponse,
)
from app.services.ingestion.pipeline import run_ingestion_pipeline

router = APIRouter()


@router.post("/", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile,
    chunking_strategy: ChunkingStrategyName,
    db: DbSessionDep,
    embeddings: EmbeddingProviderDep,
    vector_store: VectorStoreDep,
) -> DocumentUploadResponse:
    file_bytes = await file.read()
    document = await run_ingestion_pipeline(
        session=db,
        embeddings=embeddings,
        vector_store=vector_store,
        file_bytes=file_bytes,
        filename=file.filename or "upload.txt",
        content_type=file.content_type or "application/octet-stream",
        chunking_strategy_name=chunking_strategy.value,
    )
    return document


@router.get("/{document_id}", response_model=DocumentUploadResponse)
async def get_document(document_id: str, db: DbSessionDep) -> DocumentUploadResponse:
    document = await document_repo.get_document_by_id(db, uuid.UUID(document_id))
    if document is None:
        raise NotFoundError(f"Document not found: {document_id}")

    return DocumentUploadResponse(
        id=document.id,
        filename=document.filename,
        content_type=document.content_type,
        chunking_strategy=ChunkingStrategyName(document.chunking_strategy),
        status=DocumentStatus(document.status),
        chunk_count=document.chunk_count,
        uploaded_at=document.created_at,
    )
