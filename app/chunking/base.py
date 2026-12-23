"""Chunking strategy interface (Strategy design pattern)."""

from abc import ABC, abstractmethod

from app.core.exceptions import InvalidChunkingParametersError


class ChunkingStrategy(ABC):
    """Splits text into overlapping chunks.

    Concrete strategies only implement :meth:`split`; parameter validation is
    shared here so every strategy rejects the same invalid inputs.

    Args:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Raises:
        InvalidChunkingParametersError: If ``chunk_size <= 0``,
            ``chunk_overlap < 0`` or ``chunk_overlap >= chunk_size`` (the
            last case would make a sliding window never advance).
    """

    name: str = "base"

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_size <= 0:
            raise InvalidChunkingParametersError("chunk_size must be greater than 0")
        if chunk_overlap < 0:
            raise InvalidChunkingParametersError("chunk_overlap must not be negative")
        if chunk_overlap >= chunk_size:
            raise InvalidChunkingParametersError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Split ``text`` into ordered, non-empty chunks of at most ``chunk_size`` characters."""
