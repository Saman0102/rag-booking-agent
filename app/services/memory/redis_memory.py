"""Short-term conversational memory backed by Redis, with TTL + trimming."""

from __future__ import annotations

import json

from redis.asyncio import Redis

from app.schemas.booking import BookingSlots
from app.schemas.chat import Message, MessageRole

_KEY_PREFIX = "chat"
_BOOKING_KEY_PREFIX = "booking"


def _key(session_id: str) -> str:
    return f"{_KEY_PREFIX}:{session_id}"


def _booking_key(session_id: str) -> str:
    return f"{_BOOKING_KEY_PREFIX}:{session_id}"


async def get_history(redis: Redis, session_id: str) -> list[Message]:
    raw = await redis.get(_key(session_id))
    if not raw:
        return []
    items = json.loads(raw)
    return [Message(**item) for item in items]


async def append_turn(
    redis: Redis,
    *,
    session_id: str,
    user_message: str,
    assistant_message: str,
    ttl_seconds: int,
    max_turns: int,
) -> None:
    history = await get_history(redis, session_id)
    history.append(Message(role=MessageRole.USER, content=user_message))
    history.append(Message(role=MessageRole.ASSISTANT, content=assistant_message))
    # Keep only the last max_turns*2 messages (user+assistant pairs).
    trimmed = history[-(max_turns * 2) :]
    payload = json.dumps([m.model_dump() for m in trimmed])
    await redis.set(_key(session_id), payload, ex=ttl_seconds)


async def get_booking_slots(redis: Redis, session_id: str) -> BookingSlots:
    from app.schemas.booking import BookingSlots

    raw = await redis.get(_booking_key(session_id))
    if not raw:
        return BookingSlots()
    return BookingSlots.model_validate_json(raw)


async def set_booking_slots(
    redis: Redis,
    *,
    session_id: str,
    slots: BookingSlots,
    ttl_seconds: int,
) -> None:
    await redis.set(_booking_key(session_id), slots.model_dump_json(), ex=ttl_seconds)


async def clear_booking_slots(redis: Redis, session_id: str) -> None:
    await redis.delete(_booking_key(session_id))
