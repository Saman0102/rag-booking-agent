"""Classifies whether a message is starting/continuing an interview booking."""

from __future__ import annotations

from app.llm.base import LLMClient
from app.schemas.chat import Message

INTENT_SYSTEM_PROMPT = (
    "Classify if the user's latest message is about scheduling/booking an "
    "interview. Respond with exactly one word: BOOKING or QUESTION."
)


async def is_booking_intent(
    *,
    llm: LLMClient,
    message: str,
    history: list[Message],
    booking_already_active: bool,
) -> bool:
    if booking_already_active:
        return True
    messages = [{"role": "system", "content": INTENT_SYSTEM_PROMPT}]
    messages.extend(
        {"role": item.role.value, "content": item.content} for item in history
    )
    messages.append({"role": "user", "content": message})
    result = await llm.complete(messages)
    return result.strip().upper() == "BOOKING"
