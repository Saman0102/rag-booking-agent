from app.services.ingestion.chunking import FixedSizeChunker, SemanticChunker


def test_fixed_size_chunker_returns_overlapping_chunks() -> None:
    text = "one two three four five six seven eight nine ten"
    chunks = FixedSizeChunker(chunk_size=5, overlap=2).chunk(text)

    assert len(chunks) >= 2
    assert all(chunk.token_count <= 5 for chunk in chunks)
    assert chunks[0].chunk_index == 0
    assert chunks[-1].chunk_index == len(chunks) - 1


def test_semantic_chunker_keeps_chunks_under_target_size() -> None:
    text = "Alpha beta\n\nGamma delta epsilon\n\nZeta eta theta iota"
    chunks = SemanticChunker(target_size=10).chunk(text)

    assert len(chunks) >= 2
    assert all(chunk.token_count <= 10 for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)
