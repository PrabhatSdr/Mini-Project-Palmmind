"""Semantic retrieval: embed the query and search Qdrant."""

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.document_repository import DocumentRepository
from app.services.embedding_service import Embedder
from app.services.vector_service import VectorService

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk relevant to the query, with its similarity score."""

    document_id: uuid.UUID
    chunk_index: int
    text: str
    file_name: str
    page_number: int | None
    score: float


class RetrievalService:
    """Finds the top-K chunks above a similarity threshold.

    Args:
        session: Used to drop hits from documents that are not ``completed``
            (protects against vectors orphaned by a crash mid-ingestion).
        embedder: Embeds the query with the same model used for documents.
        vectors: Qdrant wrapper.
        top_k: Maximum chunks returned.
        score_threshold: Minimum cosine similarity.
    """

    def __init__(
        self,
        session: AsyncSession,
        embedder: Embedder,
        vectors: VectorService,
        top_k: int,
        score_threshold: float,
    ) -> None:
        self._documents = DocumentRepository(session)
        self._embedder = embedder
        self._vectors = vectors
        self._top_k = top_k
        self._score_threshold = score_threshold

    async def retrieve(
        self, query: str, document_ids: list[uuid.UUID] | None = None
    ) -> list[RetrievedChunk]:
        """Return relevant chunks ordered by decreasing similarity."""
        [query_vector] = await self._embedder.embed([query])
        hits = await self._vectors.search(
            query_vector,
            limit=self._top_k,
            score_threshold=self._score_threshold,
            document_ids=document_ids,
        )
        chunks = [
            RetrievedChunk(
                document_id=uuid.UUID(str(hit.payload["document_id"])),
                chunk_index=int(hit.payload.get("chunk_index", 0)),
                text=str(hit.payload.get("text", "")),
                file_name=str(hit.payload.get("file_name", "unknown")),
                page_number=hit.payload.get("page_number"),
                score=hit.score,
            )
            for hit in hits
            if hit.payload.get("document_id") and hit.payload.get("text")
        ]
        try:
            valid = await self._documents.completed_ids({chunk.document_id for chunk in chunks})
        except SQLAlchemyError:
            logger.warning("Could not verify document status; using raw hits", exc_info=True)
            return chunks
        return [chunk for chunk in chunks if chunk.document_id in valid]
