from datetime import date

import pytest

from app.schemas.booking import BookingSlots
from app.schemas.chat import Message, MessageRole
from app.services.booking.intent_detector import is_booking_intent
from app.services.booking.slot_extractor import extract_and_merge_slots
from app.services.rag.prompt_builder import build_rag_prompt
from app.services.vectorstore.base import ScoredChunk


def test_rag_prompt_contains_history_context_and_question() -> None:
    messages = build_rag_prompt(
        question="What is the refund policy?",
        history=[Message(role=MessageRole.USER, content="Hi")],
        context_chunks=[
            ScoredChunk(
                text="Refunds are available within 30 days.",
                document_id="doc-1",
                chunk_id="chunk-1",
                score=0.9,
            )
        ],
    )

    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "Hi"}
    assert "[1] Refunds are available within 30 days." in messages[-1]["content"]
    assert "What is the refund policy?" in messages[-1]["content"]


@pytest.mark.asyncio
async def test_booking_intent_accepts_case_and_whitespace(mock_llm_client) -> None:
    mock_llm_client.completions.append(" booking \n")

    assert await is_booking_intent(
        llm=mock_llm_client,
        message="I want an interview",
        history=[],
        booking_already_active=False,
    )


@pytest.mark.asyncio
async def test_slot_extraction_does_not_clear_existing_values(mock_llm_client) -> None:
    current = BookingSlots(name="Saman", interview_date=date(2026, 9, 23))
    mock_llm_client.structured_response = BookingSlots(email="saman@example.com")

    merged = await extract_and_merge_slots(
        llm=mock_llm_client,
        message="My email is saman@example.com",
        history=[],
        current_slots=current,
    )

    assert merged.name == "Saman"
    assert merged.interview_date == date(2026, 9, 23)
    assert str(merged.email) == "saman@example.com"
