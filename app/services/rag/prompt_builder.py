"""Builds grounded prompts from retrieved context + conversation history."""

from __future__ import annotations

from app.schemas.booking import BookingSlots
from app.schemas.chat import Message
from app.services.vectorstore.base import ScoredChunk

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer ONLY using the provided context. "
    "If the answer is not in the context, say you don't know. Be concise."
)


def build_rag_prompt(
    *,
    question: str,
    context_chunks: list[ScoredChunk],
    history: list[Message],
) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{index}] {chunk.text}" for index, chunk in enumerate(context_chunks, start=1)
    )
    user_content = (
        "Context:\n"
        f"{context or '(No relevant context was retrieved.)'}\n\n"
        f"Question: {question}"
    )
    messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
    messages.extend(
        {"role": message.role.value, "content": message.content} for message in history
    )
    messages.append({"role": "user", "content": user_content})
    return messages


def build_condense_query_prompt(
    *, latest_message: str, history: list[Message]
) -> list[dict[str, str]]:
    """Rewrites a follow-up message into a standalone query using history."""
    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the latest user message as one standalone search question. "
                "Resolve references using the conversation. Output only the question."
            ),
        }
    ]
    messages.extend(
        {"role": message.role.value, "content": message.content} for message in history
    )
    messages.append({"role": "user", "content": latest_message})
    return messages


def build_slot_filling_prompt(
    *, message: str, history: list[Message], current_slots: BookingSlots
) -> list[dict[str, str]]:
    """Prompts the LLM to extract/merge booking slots and ask for what's missing."""
    messages = [
        {
            "role": "system",
            "content": (
                "Extract interview booking details from the conversation. "
                "Return only the structured fields requested by the response schema. "
                "Keep existing values unless the user explicitly corrects them."
            ),
        }
    ]
    messages.extend(
        {"role": history_message.role.value, "content": history_message.content}
        for history_message in history
    )
    messages.append(
        {
            "role": "user",
            "content": (
                f"Current booking slots: {current_slots.model_dump_json()}\n"
                f"Latest message: {message}"
            ),
        }
    )
    return messages
