"""Factory that maps a strategy name to a concrete chunker."""

from app.chunking.base import ChunkingStrategy
from app.chunking.fixed import FixedSizeChunker
from app.chunking.recursive import RecursiveCharacterChunker
from app.core.exceptions import InvalidChunkingParametersError
from app.models.document import ChunkingStrategyName

_STRATEGIES: dict[ChunkingStrategyName, type[ChunkingStrategy]] = {
    ChunkingStrategyName.FIXED: FixedSizeChunker,
    ChunkingStrategyName.RECURSIVE: RecursiveCharacterChunker,
}


def get_chunker(
    strategy: ChunkingStrategyName | str, chunk_size: int, chunk_overlap: int
) -> ChunkingStrategy:
    """Build the chunker for ``strategy``.

    Adding a new strategy only requires a new class and one entry in
    ``_STRATEGIES`` (Open/Closed principle).

    Raises:
        InvalidChunkingParametersError: For unknown strategies or invalid sizes.
    """
    try:
        key = ChunkingStrategyName(strategy)
    except ValueError as exc:
        allowed = ", ".join(s.value for s in ChunkingStrategyName)
        raise InvalidChunkingParametersError(
            f"Unknown chunking strategy '{strategy}'. Allowed: {allowed}"
        ) from exc
    return _STRATEGIES[key](chunk_size=chunk_size, chunk_overlap=chunk_overlap)
