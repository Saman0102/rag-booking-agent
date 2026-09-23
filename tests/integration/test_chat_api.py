from collections.abc import AsyncIterator
from datetime import UTC, datetime, time, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.dependencies import (
    get_embedding_provider,
    get_llm_client,
    get_redis_client,
    get_session,
    get_vector_store,
)
from app.main import app
from app.models.booking import Booking
from app.schemas.booking import BookingSlots
from app.schemas.chat import MessageRole
from app.services.vectorstore.base import ScoredChunk


class InMemoryRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        self.values[key] = value

    async def delete(self, key: str) -> None:
        self.values.pop(key, None)


class FakeEmbeddings:
    async def embed_query(self, text: str) -> list[float]:
        return [1.0]


class FakeSession:
    def __init__(self) -> None:
        self.added: list[Booking] = []

    def add(self, value: Booking) -> None:
        self.added.append(value)

    async def flush(self) -> None:
        for value in self.added:
            if value.id is None:
                value.id = uuid4()

    async def commit(self) -> None:
        return None


@pytest.fixture
def chat_client(mock_llm_client, mock_vector_store):
    redis = InMemoryRedis()
    mock_vector_store.chunks = [
        ScoredChunk(
            text="Refunds are available within 30 days.",
            document_id="document-1",
            chunk_id="chunk-1",
            score=0.95,
        )
    ]
    mock_llm_client.completions.extend(
        ["QUESTION", "Refunds are available within 30 days."]
    )

    async def provide_redis() -> AsyncIterator[InMemoryRedis]:
        yield redis

    session = FakeSession()

    async def provide_session() -> AsyncIterator[FakeSession]:
        yield session

    app.dependency_overrides[get_redis_client] = provide_redis
    app.dependency_overrides[get_session] = provide_session
    app.dependency_overrides[get_llm_client] = lambda: mock_llm_client
    app.dependency_overrides[get_embedding_provider] = lambda: FakeEmbeddings()
    app.dependency_overrides[get_vector_store] = lambda: mock_vector_store
    with TestClient(app) as client:
        yield client, redis, mock_llm_client, session
    app.dependency_overrides.clear()


def test_chat_returns_grounded_answer_and_persists_history(chat_client) -> None:
    client, redis, llm, _ = chat_client

    response = client.post(
        "/api/v1/chat/",
        json={"session_id": "session-1", "message": "What is the refund policy?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "session-1",
        "answer": "Refunds are available within 30 days.",
        "sources": [
            {
                "document_id": "document-1",
                "chunk_id": "chunk-1",
                "snippet": "Refunds are available within 30 days.",
            }
        ],
        "booking_in_progress": False,
    }
    assert "chat:session-1" in redis.values

    history_response = client.get("/api/v1/chat/session-1/history")
    assert history_response.status_code == 200
    assert [item["role"] for item in history_response.json()] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert len(llm.messages) == 2


def test_chat_completes_interview_booking(chat_client) -> None:
    client, redis, llm, session = chat_client
    tomorrow = datetime.now(UTC).date() + timedelta(days=1)
    llm.completions[:] = ["BOOKING"]
    llm.structured_response = BookingSlots(
        name="Saman",
        email="saman@example.com",
        interview_date=tomorrow,
        interview_time=time(10, 0),
    )

    response = client.post(
        "/api/v1/chat/",
        json={"session_id": "booking-session", "message": "Book an interview."},
    )

    assert response.status_code == 200
    assert response.json()["booking_in_progress"] is False
    assert response.json()["answer"] == "Your interview has been booked successfully."
    assert len(session.added) == 1
    assert str(session.added[0].email) == "saman@example.com"
    assert "booking:booking-session" not in redis.values
