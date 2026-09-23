"""Pydantic I/O models for the conversational RAG API."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    role: MessageRole
    content: str


class SourceCitation(BaseModel):
    document_id: str
    chunk_id: str
    snippet: str


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    booking_in_progress: bool = False
