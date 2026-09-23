"""One-off script to seed sample data for local testing."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.db.session import async_session_factory
from app.services.embeddings.openai_provider import OpenAIEmbeddingProvider
from app.services.ingestion.pipeline import run_ingestion_pipeline
from app.services.vectorstore.qdrant_store import QdrantStore


async def main(file_path: Path, chunking_strategy: str) -> None:
    settings = get_settings()
    suffix = file_path.suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ValueError("Seed file must have a .pdf or .txt extension.")
    content_type = "application/pdf" if suffix == ".pdf" else "text/plain"

    async with async_session_factory() as session:
        result = await run_ingestion_pipeline(
            session=session,
            embeddings=OpenAIEmbeddingProvider(settings),
            vector_store=QdrantStore(settings),
            file_bytes=file_path.read_bytes(),
            filename=file_path.name,
            content_type=content_type,
            chunking_strategy_name=chunking_strategy,
        )
    print(f"Seeded {result.filename} as {result.id} ({result.chunk_count} chunks).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest a document into the local stack."
    )
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--chunking-strategy",
        choices=("fixed_size", "semantic"),
        default="semantic",
    )
    arguments = parser.parse_args()
    asyncio.run(main(arguments.file, arguments.chunking_strategy))
