"""Fixed-size sliding-window chunking."""

from app.chunking.base import ChunkingStrategy


class FixedSizeChunker(ChunkingStrategy):
    """Cuts text every ``chunk_size - chunk_overlap`` characters.

    Simple and predictable: every chunk (except possibly the last) has exactly
    ``chunk_size`` characters. It ignores sentence boundaries, which is its
    main weakness compared with :class:`RecursiveCharacterChunker`.

    Example:
        With ``chunk_size=10`` and ``chunk_overlap=3`` the windows start at
        offsets 0, 7, 14, ... so each chunk repeats the previous chunk's last
        3 characters.
    """

    name = "fixed"

    def split(self, text: str) -> list[str]:
        if not text.strip():
            return []
        step = self.chunk_size - self.chunk_overlap  # > 0, guaranteed by the base class
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break  # the window already reached the end; avoid a redundant tail chunk
        return chunks
