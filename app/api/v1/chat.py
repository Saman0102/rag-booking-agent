"""Conversational RAG + booking endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.dependencies import (
    DbSessionDep,
    EmbeddingProviderDep,
    LLMClientDep,
    RedisDep,
    VectorStoreDep,
)
from app.schemas.chat import ChatRequest, ChatResponse, SourceCitation
from app.services.booking.booking_service import finalize_booking
from app.services.booking.intent_detector import is_booking_intent
from app.services.booking.slot_extractor import extract_and_merge_slots
from app.services.memory.redis_memory import (
    append_turn,
    clear_booking_slots,
    get_booking_slots,
    set_booking_slots,
)
from app.services.memory.redis_memory import get_history as get_memory_history
from app.services.rag.generator import generate_answer
from app.services.rag.prompt_builder import build_condense_query_prompt
from app.services.rag.retriever import retrieve_relevant_chunks

router = APIRouter()


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: DbSessionDep,
    redis: RedisDep,
    llm: LLMClientDep,
    embeddings: EmbeddingProviderDep,
    vector_store: VectorStoreDep,
) -> ChatResponse:
    settings = get_settings()
    history = await get_memory_history(redis, request.session_id)
    slots = await get_booking_slots(redis, request.session_id)
    booking_active = any(value is not None for value in slots.model_dump().values())

    if await is_booking_intent(
        llm=llm,
        message=request.message,
        history=history,
        booking_already_active=booking_active,
    ):
        slots = await extract_and_merge_slots(
            llm=llm,
            message=request.message,
            history=history,
            current_slots=slots,
        )
        if not slots.is_complete():
            await set_booking_slots(
                redis,
                session_id=request.session_id,
                slots=slots,
                ttl_seconds=settings.chat_memory_ttl_seconds,
            )
            missing = [
                field for field, value in slots.model_dump().items() if value is None
            ]
            answer = f"Please provide: {', '.join(missing)}."
            await append_turn(
                redis,
                session_id=request.session_id,
                user_message=request.message,
                assistant_message=answer,
                ttl_seconds=settings.chat_memory_ttl_seconds,
                max_turns=settings.chat_memory_max_turns,
            )
            return ChatResponse(
                session_id=request.session_id,
                answer=answer,
                booking_in_progress=True,
            )

        await finalize_booking(db, session_id=request.session_id, slots=slots)
        await db.commit()
        await clear_booking_slots(redis, request.session_id)
        answer = "Your interview has been booked successfully."
        await append_turn(
            redis,
            session_id=request.session_id,
            user_message=request.message,
            assistant_message=answer,
            ttl_seconds=settings.chat_memory_ttl_seconds,
            max_turns=settings.chat_memory_max_turns,
        )
        return ChatResponse(
            session_id=request.session_id,
            answer=answer,
            booking_in_progress=False,
        )

    standalone_query = request.message
    if history:
        standalone_query = await llm.complete(
            build_condense_query_prompt(latest_message=request.message, history=history)
        )
    chunks = await retrieve_relevant_chunks(
        query=standalone_query,
        embeddings=embeddings,
        vector_store=vector_store,
        top_k=settings.retrieval_top_k,
    )
    answer = await generate_answer(
        llm=llm,
        question=standalone_query,
        context_chunks=chunks,
        history=history,
    )
    await append_turn(
        redis,
        session_id=request.session_id,
        user_message=request.message,
        assistant_message=answer,
        ttl_seconds=settings.chat_memory_ttl_seconds,
        max_turns=settings.chat_memory_max_turns,
    )
    return ChatResponse(
        session_id=request.session_id,
        answer=answer,
        sources=[
            SourceCitation(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                snippet=chunk.text[:300],
            )
            for chunk in chunks
        ],
    )


@router.get("/{session_id}/history")
async def get_history(session_id: str, redis: RedisDep) -> list[dict[str, str]]:
    history = await get_memory_history(redis, session_id)
    return [message.model_dump(mode="json") for message in history]
