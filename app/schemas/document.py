"""Pydantic I/O models for the ingestion API."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field


class ChunkingStrategyName(StrEnum):
    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentUploadResponse(BaseModel):
    id: UUID
    filename: str
    content_type: str
    chunking_strategy: ChunkingStrategyName
    status: DocumentStatus
    chunk_count: int = Field(ge=0)
    uploaded_at: datetime
