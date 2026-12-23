"""Data access for documents and chunk references."""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import DocumentChunk
from app.models.document import Document, DocumentStatus


class DocumentRepository:
    """Encapsulates SQL for :class:`Document` and :class:`DocumentChunk`.

    The repository never commits; the calling service owns the transaction.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, document_id: uuid.UUID) -> Document | None:
        return await self._session.get(Document, document_id)

    async def get_by_hash(self, file_hash: str) -> Document | None:
        result = await self._session.execute(
            select(Document).where(Document.file_hash == file_hash)
        )
        return result.scalar_one_or_none()

    async def completed_ids(self, document_ids: set[uuid.UUID]) -> set[uuid.UUID]:
        """Return the subset of ``document_ids`` whose ingestion completed."""
        if not document_ids:
            return set()
        result = await self._session.execute(
            select(Document.id).where(
                Document.id.in_(document_ids), Document.status == DocumentStatus.COMPLETED
            )
        )
        return set(result.scalars().all())

    async def add(self, document: Document) -> Document:
        self._session.add(document)
        await self._session.flush()
        return document

    async def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        self._session.add_all(chunks)
        await self._session.flush()

    async def delete(self, document: Document) -> None:
        await self._session.delete(document)
        await self._session.flush()

    async def mark_completed(self, document: Document, total_chunks: int) -> None:
        document.status = DocumentStatus.COMPLETED
        document.total_chunks = total_chunks
        document.error_message = None
        await self._session.flush()

    async def mark_failed(self, document: Document, error_message: str) -> None:
        document.status = DocumentStatus.FAILED
        document.error_message = error_message[:1000]
        await self._session.flush()
