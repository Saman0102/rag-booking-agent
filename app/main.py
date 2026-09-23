"""FastAPI application entrypoint."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import text

from app.api.v1 import chat, ingestion
from app.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    configure_logging()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RAG Backend",
        version="0.1.0",
        lifespan=lifespan,
    )
    register_exception_handlers(app)
    app.include_router(ingestion.router, prefix="/api/v1/documents", tags=["ingestion"])
    app.include_router(chat.router, prefix="/api/v1/chat", tags=["chat"])

    @app.get("/", tags=["health"])
    async def root() -> dict[str, str]:
        return {
            "name": "RAG Backend",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        from app.db.session import engine

        checks: dict[str, str] = {}
        try:
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
            checks["postgres"] = "ok"
        except (OSError, RuntimeError):
            checks["postgres"] = "unavailable"

        redis = Redis.from_url(settings.redis_url)
        try:
            await redis.ping()
            checks["redis"] = "ok"
        except (OSError, RuntimeError):
            checks["redis"] = "unavailable"
        finally:
            await redis.aclose()

        qdrant = AsyncQdrantClient(url=settings.qdrant_url)
        try:
            await qdrant.get_collections()
            checks["qdrant"] = "ok"
        except (OSError, RuntimeError):
            checks["qdrant"] = "unavailable"
        finally:
            await qdrant.close()

        status = "ok" if all(value == "ok" for value in checks.values()) else "degraded"
        return {"status": status, "env": settings.app_env, **checks}

    return app


app = create_app()
