"""Combines all v1 sub-routers into one, mounted in app.main."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import chat, ingestion

api_router = APIRouter()
api_router.include_router(ingestion.router, prefix="/documents", tags=["ingestion"])
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])
