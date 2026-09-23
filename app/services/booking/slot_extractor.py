"""Extracts/merges BookingSlots from conversation using LLM structured output."""

from __future__ import annotations

from app.llm.base import LLMClient
from app.schemas.booking import BookingSlots
from app.schemas.chat import Message


async def extract_and_merge_slots(
    *,
    llm: LLMClient,
    message: str,
    history: list[Message],
    current_slots: BookingSlots,
) -> BookingSlots:
    from app.services.rag.prompt_builder import build_slot_filling_prompt

    extracted = await llm.complete_structured(
        build_slot_filling_prompt(
            message=message, history=history, current_slots=current_slots
        ),
        response_model=BookingSlots,
    )
    merged = current_slots.model_copy(deep=True)
    for field_name in BookingSlots.model_fields:
        value = getattr(extracted, field_name)
        if value is not None:
            setattr(merged, field_name, value)
    return merged
