"""Qdrant vector storage and similarity search."""

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from app.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VectorPoint:
    """A chunk embedding with its payload, ready to upsert."""

    point_id: uuid.UUID
    vector: list[float]
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A search result returned by Qdrant."""

    point_id: str
    score: float
    payload: dict[str, Any]


class VectorService:
    """Thin, typed wrapper over the Qdrant client.

    Every Qdrant exception is translated into :class:`VectorStoreError` so
    callers never depend on client-library exception types.
    """

    def __init__(self, client: AsyncQdrantClient, collection: str, batch_size: int) -> None:
        self._client = client
        self._collection = collection
        self._batch_size = batch_size

    async def upsert(self, points: list[VectorPoint]) -> None:
        """Insert points in batches and wait until they are persisted."""
        try:
            for start in range(0, len(points), self._batch_size):
                batch = points[start : start + self._batch_size]
                await self._client.upsert(
                    collection_name=self._collection,
                    points=[
                        qm.PointStruct(id=str(p.point_id), vector=p.vector, payload=p.payload)
                        for p in batch
                    ],
                    wait=True,
                )
        except Exception as exc:
            logger.exception("Qdrant upsert failed", extra={"points": len(points)})
            raise VectorStoreError("Failed to store vectors in Qdrant") from exc

    async def delete_document(self, document_id: uuid.UUID) -> None:
        """Delete every point belonging to ``document_id`` (used for rollback)."""
        try:
            await self._client.delete(
                collection_name=self._collection,
                points_selector=qm.FilterSelector(filter=self._document_filter([document_id])),
                wait=True,
            )
        except Exception as exc:
            logger.exception("Qdrant delete failed", extra={"document_id": str(document_id)})
            raise VectorStoreError("Failed to delete vectors from Qdrant") from exc

    async def search(
        self,
        vector: list[float],
        limit: int,
        score_threshold: float,
        document_ids: list[uuid.UUID] | None = None,
    ) -> list[SearchHit]:
        """Return the ``limit`` most similar chunks scoring at least ``score_threshold``.

        Args:
            vector: Normalized query embedding.
            limit: Top-K.
            score_threshold: Minimum cosine similarity; weaker matches are dropped.
            document_ids: Optional allow-list of documents to search within.
        """
        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=self._document_filter(document_ids) if document_ids else None,
                with_payload=True,
            )
        except Exception as exc:
            logger.exception("Qdrant search failed")
            raise VectorStoreError("Vector search is currently unavailable") from exc
        return [
            SearchHit(point_id=str(point.id), score=float(point.score), payload=point.payload or {})
            for point in response.points
        ]

    async def count_document_points(self, document_id: uuid.UUID) -> int:
        """Count stored points for a document (used by tests and consistency checks)."""
        result = await self._client.count(
            collection_name=self._collection,
            count_filter=self._document_filter([document_id]),
            exact=True,
        )
        return result.count

    @staticmethod
    def _document_filter(document_ids: list[uuid.UUID]) -> qm.Filter:
        return qm.Filter(
            must=[
                qm.FieldCondition(
                    key="document_id",
                    match=qm.MatchAny(any=[str(doc_id) for doc_id in document_ids]),
                )
            ]
        )
