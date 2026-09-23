"""LLM client interface — swap providers without touching services/."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...

    async def complete_structured(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> T: ...
