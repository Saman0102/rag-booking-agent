"""Concrete LLM client(s) + a factory keyed off Settings.llm_provider."""

from __future__ import annotations

import json
from typing import Any, TypeVar, cast

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.config import LLMProvider, Settings
from app.llm.base import LLMClient

T = TypeVar("T", bound=BaseModel)


class OpenAIChatClient:
    def __init__(self, settings: Settings) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.llm_model

    async def complete(self, messages: list[dict[str, str]]) -> str:
        response = await self._client.chat.completions.create(
            model=self._model, messages=cast(Any, messages)
        )
        return response.choices[0].message.content or ""

    async def complete_structured(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> T:
        schema = response_model.model_json_schema()
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=cast(Any, messages),
            response_format=cast(
                Any,
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "schema": schema,
                        "strict": True,
                    },
                },
            ),
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("OpenAI structured response was empty.")
        payload = json.loads(content)
        return response_model.model_validate(payload)


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == LLMProvider.OPENAI:
        return OpenAIChatClient(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
