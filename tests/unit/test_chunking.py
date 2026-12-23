"""Chunking strategy tests."""

import itertools

import pytest

from app.chunking import FixedSizeChunker, RecursiveCharacterChunker, get_chunker
from app.core.exceptions import InvalidChunkingParametersError

TEXT = (
    "Annual leave is 18 days. Unused days may be carried forward.\n\n"
    "Sick leave is 12 days per year. A medical certificate is required after two days.\n\n"
    "Parental leave is available to all employees after six months of service."
)


class TestFixedSizeChunker:
    def test_chunks_respect_size_and_order(self) -> None:
        text = "".join(chr(ord("a") + i % 26) for i in range(100))
        chunks = FixedSizeChunker(chunk_size=30, chunk_overlap=10).split(text)
        assert all(len(c) <= 30 for c in chunks)
        assert chunks[0] == text[:30]
        assert chunks[1] == text[20:50]  # step = size - overlap = 20
        assert chunks[-1].endswith(text[-5:])

    def test_overlap_is_shared_between_neighbours(self) -> None:
        text = "x" * 10 + "y" * 10 + "z" * 10
        chunks = FixedSizeChunker(chunk_size=15, chunk_overlap=5).split(text)
        for left, right in itertools.pairwise(chunks):
            assert left[-5:] == right[:5]

    def test_short_text_single_chunk_and_empty_text(self) -> None:
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=10)
        assert chunker.split("hello world") == ["hello world"]
        assert chunker.split("   \n ") == []

    def test_no_redundant_tail_chunk(self) -> None:
        chunks = FixedSizeChunker(chunk_size=10, chunk_overlap=2).split("a" * 10)
        assert chunks == ["a" * 10]


class TestRecursiveChunker:
    def test_prefers_paragraph_boundaries(self) -> None:
        chunks = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=0).split(TEXT)
        assert len(chunks) == 3
        assert chunks[0].startswith("Annual leave")
        assert chunks[1].startswith("Sick leave")
        assert chunks[2].startswith("Parental leave")

    def test_falls_back_to_sentences_and_words(self) -> None:
        chunks = RecursiveCharacterChunker(chunk_size=40, chunk_overlap=0).split(TEXT)
        assert all(len(c) <= 40 for c in chunks)
        # No word is cut in half: every chunk is made of whole words from the text.
        words = set(TEXT.split())
        for chunk in chunks:
            assert set(chunk.split()) <= words

    def test_character_fallback_for_long_words(self) -> None:
        chunks = RecursiveCharacterChunker(chunk_size=10, chunk_overlap=2).split("z" * 35)
        assert all(len(c) <= 10 for c in chunks)
        assert "".join(chunks).count("z") >= 35

    def test_overlap_carries_context(self) -> None:
        text = " ".join(f"word{i}" for i in range(60))
        chunks = RecursiveCharacterChunker(chunk_size=50, chunk_overlap=15).split(text)
        assert len(chunks) > 1
        for left, right in itertools.pairwise(chunks):
            assert left.split()[-1] in right.split()

    def test_preserves_all_content(self) -> None:
        chunks = RecursiveCharacterChunker(chunk_size=60, chunk_overlap=0).split(TEXT)
        assert " ".join(" ".join(chunks).split()) == " ".join(TEXT.split())


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150)],
)
@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_invalid_parameters_rejected(strategy: str, size: int, overlap: int) -> None:
    with pytest.raises(InvalidChunkingParametersError):
        get_chunker(strategy, size, overlap)


def test_factory_returns_strategy_and_rejects_unknown() -> None:
    assert isinstance(get_chunker("fixed", 100, 10), FixedSizeChunker)
    assert isinstance(get_chunker("recursive", 100, 10), RecursiveCharacterChunker)
    with pytest.raises(InvalidChunkingParametersError, match="Unknown chunking strategy"):
        get_chunker("semantic", 100, 10)
