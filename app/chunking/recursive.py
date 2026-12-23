"""Recursive character chunking that respects natural text boundaries."""

from app.chunking.base import ChunkingStrategy

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


class RecursiveCharacterChunker(ChunkingStrategy):
    """Splits on the coarsest separator that keeps pieces under ``chunk_size``.

    The hierarchy is paragraphs (``\\n\\n``) -> lines -> sentences -> clauses ->
    words -> characters. Small pieces are then greedily merged back together
    up to ``chunk_size``, carrying the last ``chunk_overlap`` characters' worth
    of pieces into the next chunk so context is not lost at boundaries.

    Args:
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Approximate characters of overlap between chunks.
        separators: Ordered separators, coarsest first. ``""`` means "split
            into single characters" and must be last.
    """

    name = "recursive"

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators

    def split(self, text: str) -> list[str]:
        if not text.strip():
            return []
        return [chunk for chunk in self._split(text, self.separators) if chunk]

    def _split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text.strip()]

        separator, remaining = self._pick_separator(text, separators)
        pieces = self._split_keep_separator(text, separator)

        chunks: list[str] = []
        small_pieces: list[str] = []
        for piece in pieces:
            if len(piece) <= self.chunk_size:
                small_pieces.append(piece)
                continue
            # Flush what we have, then recurse into the oversized piece with finer separators.
            if small_pieces:
                chunks.extend(self._merge(small_pieces))
                small_pieces = []
            chunks.extend(self._split(piece, remaining))
        if small_pieces:
            chunks.extend(self._merge(small_pieces))
        return chunks

    @staticmethod
    def _pick_separator(text: str, separators: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
        for index, separator in enumerate(separators):
            if separator == "" or separator in text:
                return separator, separators[index + 1 :]
        return "", ()

    @staticmethod
    def _split_keep_separator(text: str, separator: str) -> list[str]:
        """Split while keeping the separator attached to the preceding piece.

        Keeping separators means joining pieces with ``""`` reproduces the
        original text exactly (sentences keep their full stop, etc.).
        """
        if separator == "":
            return list(text)
        parts = text.split(separator)
        pieces = [part + separator for part in parts[:-1]]
        pieces.append(parts[-1])
        return [piece for piece in pieces if piece]

    def _merge(self, pieces: list[str]) -> list[str]:
        """Greedily combine small pieces into chunks with overlap."""
        chunks: list[str] = []
        window: list[str] = []
        window_len = 0
        for piece in pieces:
            if window and window_len + len(piece) > self.chunk_size:
                chunks.append("".join(window).strip())
                # Drop pieces from the front until only the overlap remains
                # and the next piece fits.
                while window and (
                    window_len > self.chunk_overlap or window_len + len(piece) > self.chunk_size
                ):
                    window_len -= len(window.pop(0))
            window.append(piece)
            window_len += len(piece)
        if window:
            chunks.append("".join(window).strip())
        return [chunk for chunk in chunks if chunk]
