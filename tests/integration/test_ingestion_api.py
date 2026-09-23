from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_embedding_provider, get_session, get_vector_store
from app.main import app
from app.schemas.document import (
    ChunkingStrategyName,
    DocumentStatus,
    DocumentUploadResponse,
)


class FakeSession:
    pass


class FakeEmbeddings:
    pass


class FakeVectorStore:
    pass


@pytest.fixture
def ingestion_client(monkeypatch):
    expected = DocumentUploadResponse(
        id=uuid4(),
        filename="notes.txt",
        content_type="text/plain",
        chunking_strategy=ChunkingStrategyName.SEMANTIC,
        status=DocumentStatus.COMPLETED,
        chunk_count=1,
        uploaded_at=datetime.now(UTC),
    )

    async def provide_session():
        yield FakeSession()

    async def fake_pipeline(**kwargs):
        assert kwargs["file_bytes"] == b"hello from the integration test"
        assert kwargs["filename"] == "notes.txt"
        assert kwargs["content_type"] == "text/plain"
        assert kwargs["chunking_strategy_name"] == "semantic"
        return expected

    monkeypatch.setattr("app.api.v1.ingestion.run_ingestion_pipeline", fake_pipeline)
    app.dependency_overrides[get_session] = provide_session
    app.dependency_overrides[get_embedding_provider] = lambda: FakeEmbeddings()
    app.dependency_overrides[get_vector_store] = lambda: FakeVectorStore()
    with TestClient(app) as client:
        yield client, expected
    app.dependency_overrides.clear()


def test_upload_document_accepts_text_file(ingestion_client) -> None:
    client, expected = ingestion_client

    response = client.post(
        "/api/v1/documents/",
        params={"chunking_strategy": "semantic"},
        files={"file": ("notes.txt", b"hello from the integration test", "text/plain")},
    )

    assert response.status_code == 201
    assert response.json()["id"] == str(expected.id)
    assert response.json()["filename"] == "notes.txt"
    assert response.json()["chunking_strategy"] == "semantic"
    assert response.json()["status"] == "completed"
