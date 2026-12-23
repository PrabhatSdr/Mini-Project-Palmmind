"""Sentence-Transformers embedding service."""

import asyncio
import logging
from typing import Any, Protocol

from app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Interface the rest of the application depends on (eases testing)."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def max_tokens(self) -> int: ...

    def count_tokens(self, texts: list[str]) -> list[int]: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Wraps a ``SentenceTransformer`` model loaded once at startup.

    Encoding is CPU-bound, so it runs in a worker thread; a semaphore keeps
    concurrent requests from oversubscribing the CPU.

    Args:
        model_name: Hugging Face model id, e.g. ``sentence-transformers/all-MiniLM-L6-v2``.
        expected_dimension: Dimension the Qdrant collection is configured with.
        batch_size: Texts per forward pass.
        device: ``"cpu"`` or ``"cuda"``.

    Raises:
        RuntimeError: If the loaded model's dimension differs from ``expected_dimension``.
    """

    def __init__(
        self, model_name: str, expected_dimension: int, batch_size: int, device: str = "cpu"
    ) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, done once

        self._model = SentenceTransformer(model_name, device=device)
        self._model_name = model_name.rsplit("/", 1)[-1]
        self._batch_size = batch_size
        self._semaphore = asyncio.Semaphore(1)
        # Renamed in newer sentence-transformers; support both spellings.
        model: Any = self._model
        if hasattr(model, "get_embedding_dimension"):
            dimension = model.get_embedding_dimension()
        else:
            dimension = model.get_sentence_embedding_dimension()
        if dimension != expected_dimension:
            raise RuntimeError(
                f"Embedding model produces {dimension}-d vectors but EMBEDDING_DIMENSION="
                f"{expected_dimension}"
            )
        self._dimension = int(dimension)
        max_seq_length = self._model.max_seq_length
        if max_seq_length is None:
            raise RuntimeError("Embedding model does not declare a maximum sequence length")
        self._max_tokens = int(max_seq_length)
        logger.info(
            "Embedding model loaded",
            extra={"model": model_name, "dimension": dimension, "max_tokens": self.max_tokens},
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_tokens(self) -> int:
        """Maximum word-piece tokens per input; longer input is silently truncated by the model."""
        return self._max_tokens

    def count_tokens(self, texts: list[str]) -> list[int]:
        """Count tokens (including [CLS]/[SEP]) exactly as the model will see them."""
        encoded = self._model.tokenizer(texts, add_special_tokens=True, truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return L2-normalised embeddings, so dot product equals cosine similarity.

        Raises:
            EmbeddingError: If the model fails to encode the batch.
        """
        if not texts:
            return []
        async with self._semaphore:
            try:
                vectors = await asyncio.to_thread(
                    self._model.encode,
                    texts,
                    batch_size=self._batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except Exception as exc:
                logger.exception("Embedding failed")
                raise EmbeddingError("Failed to generate embeddings") from exc
        return [vector.tolist() for vector in vectors]
