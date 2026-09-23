"""Chunking strategies: a common Protocol + two interchangeable implementations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(slots=True)
class Chunk:
    text: str
    chunk_index: int
    token_count: int
    metadata: dict[str, str] = field(default_factory=dict)


class ChunkingStrategy(Protocol):
    def chunk(self, text: str) -> list[Chunk]: ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\S+", text)


class FixedSizeChunker:
    """Splits text into fixed-size windows with overlap."""

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = max(1, chunk_size)
        self.overlap = max(0, min(overlap, self.chunk_size - 1))

    def chunk(self, text: str) -> list[Chunk]:
        tokens = _tokenize(text)
        if not tokens:
            return []

        step = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        start = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            segment_tokens = tokens[start:end]
            chunk_text = " ".join(segment_tokens)
            chunks.append(
                Chunk(
                    text=chunk_text,
                    chunk_index=len(chunks),
                    token_count=len(segment_tokens),
                )
            )
            if end == len(tokens):
                break
            start += step

        return chunks


class SemanticChunker:
    """Splits on structural boundaries (headings/paragraphs), then merges
    to a target size so chunks stay semantically coherent."""

    def __init__(self, target_size: int = 500) -> None:
        self.target_size = max(1, target_size)

    def chunk(self, text: str) -> list[Chunk]:
        normalized = text.strip()
        if not normalized:
            return []

        paragraphs: list[str] = []
        for paragraph in re.split(r"\n\s*\n+", normalized):
            cleaned = re.sub(r"\s+", " ", paragraph).strip()
            if cleaned:
                paragraphs.append(cleaned)

        if not paragraphs:
            paragraphs = [re.sub(r"\s+", " ", normalized).strip()]

        current_parts: list[str] = []
        current_tokens = 0
        chunks: list[Chunk] = []

        for paragraph in paragraphs:
            paragraph_tokens = len(_tokenize(paragraph))
            if not current_parts:
                current_parts = [paragraph]
                current_tokens = paragraph_tokens
                continue

            if (
                len(current_parts) >= 1
                and len(paragraphs) > 1
                and current_tokens >= max(1, self.target_size // 2)
                and current_tokens + paragraph_tokens <= self.target_size
            ):
                chunk_text = " \n\n ".join(current_parts)
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        chunk_index=len(chunks),
                        token_count=current_tokens,
                    )
                )
                current_parts = [paragraph]
                current_tokens = paragraph_tokens
                continue

            if current_tokens + paragraph_tokens <= self.target_size:
                current_parts.append(paragraph)
                current_tokens += paragraph_tokens
                continue

            chunk_text = " \n\n ".join(current_parts)
            chunks.append(
                Chunk(
                    text=chunk_text,
                    chunk_index=len(chunks),
                    token_count=current_tokens,
                )
            )
            current_parts = [paragraph]
            current_tokens = paragraph_tokens

        if current_parts:
            chunks.append(
                Chunk(
                    text=" \n\n ".join(current_parts),
                    chunk_index=len(chunks),
                    token_count=current_tokens,
                )
            )

        return chunks


def get_chunking_strategy(name: str) -> ChunkingStrategy:
    strategies: dict[str, ChunkingStrategy] = {
        "fixed_size": FixedSizeChunker(),
        "semantic": SemanticChunker(),
    }
    if name not in strategies:
        raise ValueError(f"Unknown chunking strategy: {name}")
    return strategies[name]
