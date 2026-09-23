"""Calls the LLM with a grounded prompt and returns the final answer."""

from __future__ import annotations

from app.llm.base import LLMClient
from app.schemas.chat import Message
from app.services.vectorstore.base import ScoredChunk


async def generate_answer(
    *,
    llm: LLMClient,
    question: str,
    context_chunks: list[ScoredChunk],
    history: list[Message],
) -> str:
    from app.services.rag.prompt_builder import build_rag_prompt

    messages = build_rag_prompt(
        question=question, context_chunks=context_chunks, history=history
    )
    return await llm.complete(messages)
