"""Document ingestion pipeline: validate -> extract -> chunk -> embed -> store."""

import asyncio
import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import timedelta

from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.chunking.base import ChunkingStrategy
from app.chunking.factory import get_chunker
from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    DatabaseError,
    DuplicateDocumentError,
    EmptyDocumentError,
    IngestionError,
    InvalidChunkingParametersError,
    TokenLimitExceededError,
)
from app.db.base import utc_now
from app.models.chunk import DocumentChunk
from app.models.document import ChunkingStrategyName, Document, DocumentStatus
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import IngestedDocument
from app.services.embedding_service import Embedder
from app.services.extraction_service import ExtractedDocument, ExtractionService
from app.services.vector_service import VectorPoint, VectorService
from app.utils.file_utils import (
    detect_file_type,
    read_upload_limited,
    sanitize_file_name,
    sha256_hex,
)

logger = logging.getLogger(__name__)

# A "processing" record older than this is assumed to belong to a crashed worker.
STALE_PROCESSING_AFTER = timedelta(minutes=15)


@dataclass(frozen=True, slots=True)
class PreparedChunk:
    """A chunk ready for embedding."""

    chunk_id: uuid.UUID
    index: int
    page_number: int | None
    text: str
    content_hash: str
    token_count: int = 0


class IngestionService:
    """Coordinates the ingestion of one uploaded file.

    Consistency strategy (no distributed transaction exists between
    PostgreSQL and Qdrant):

    1. Insert the document row with status ``processing`` and commit.
    2. Embed and upsert vectors to Qdrant.
    3. Insert chunk references and mark the document ``completed`` in one
       transaction.
    4. If 2 or 3 fails, delete the document's vectors (compensating action)
       and mark the row ``failed``. A failed document can be re-uploaded.
    """

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        extractor: ExtractionService,
        embedder: Embedder,
        vectors: VectorService,
    ) -> None:
        self._session = session
        self._repo = DocumentRepository(session)
        self._settings = settings
        self._extractor = extractor
        self._embedder = embedder
        self._vectors = vectors

    async def ingest(
        self,
        upload: UploadFile,
        strategy: ChunkingStrategyName,
        chunk_size: int,
        chunk_overlap: int,
    ) -> IngestedDocument:
        """Ingest ``upload`` and return the stored document summary.

        Raises:
            AppError: Subclasses describing exactly what went wrong.
        """
        if chunk_size > self._settings.max_chunk_size:
            raise InvalidChunkingParametersError(
                f"chunk_size must not exceed {self._settings.max_chunk_size} characters"
            )
        chunker = get_chunker(strategy, chunk_size, chunk_overlap)

        file_name = sanitize_file_name(upload.filename)
        content = await read_upload_limited(upload, self._settings.max_upload_size_bytes)
        if not content.strip():
            raise EmptyDocumentError("The uploaded file is empty")
        file_type = detect_file_type(file_name, upload.content_type, content)
        file_hash = sha256_hex(content)

        await self._handle_existing(file_hash)

        extracted = await self._extractor.extract(content, file_type)
        chunks = await self._prepare_chunks(extracted, chunker)

        document = Document(
            id=uuid.uuid4(),
            file_name=file_name,
            file_type=file_type,
            file_size=len(content),
            file_hash=file_hash,
            chunking_strategy=ChunkingStrategyName(strategy),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            total_chunks=0,
            page_count=extracted.page_count,
            embedding_model=self._embedder.model_name,
            status=DocumentStatus.PROCESSING,
        )
        try:
            await self._repo.add(document)
            await self._session.commit()
        except IntegrityError as exc:
            # Another request with the same file won the race on the unique hash.
            await self._session.rollback()
            raise DuplicateDocumentError("This document is already being ingested") from exc
        except SQLAlchemyError as exc:
            await self._session.rollback()
            raise DatabaseError("Could not save document metadata") from exc

        try:
            await self._store_vectors(document, chunks)
            await self._repo.add_chunks(
                [
                    DocumentChunk(
                        id=chunk.chunk_id,
                        document_id=document.id,
                        chunk_index=chunk.index,
                        page_number=chunk.page_number,
                        char_count=len(chunk.text),
                        token_count=chunk.token_count,
                        content_hash=chunk.content_hash,
                    )
                    for chunk in chunks
                ]
            )
            await self._repo.mark_completed(document, total_chunks=len(chunks))
            await self._session.commit()
        except Exception as exc:
            await self._rollback_ingestion(document, exc)
            if isinstance(exc, AppError):
                raise
            raise IngestionError("Document ingestion failed; no data was kept") from exc

        logger.info(
            "Document ingested",
            extra={
                "document_id": str(document.id),
                "chunks": len(chunks),
                "strategy": document.chunking_strategy.value,
            },
        )
        return IngestedDocument(
            document_id=document.id,
            file_name=document.file_name,
            file_type=document.file_type.value,
            file_size=document.file_size,
            chunking_strategy=document.chunking_strategy,
            chunk_size=document.chunk_size,
            chunk_overlap=document.chunk_overlap,
            total_chunks=document.total_chunks,
            page_count=document.page_count,
            embedding_model=document.embedding_model,
            status=document.status,
        )

    async def _handle_existing(self, file_hash: str) -> None:
        """Reject duplicates; clean up leftovers of failed or crashed ingestions."""
        existing = await self._repo.get_by_hash(file_hash)
        if existing is None:
            return
        if existing.status is DocumentStatus.COMPLETED:
            raise DuplicateDocumentError(
                "This document has already been ingested",
                {"document_id": str(existing.id), "file_name": existing.file_name},
            )
        if (
            existing.status is DocumentStatus.PROCESSING
            and utc_now() - existing.updated_at < STALE_PROCESSING_AFTER
        ):
            raise DuplicateDocumentError(
                "This document is currently being ingested", {"document_id": str(existing.id)}
            )
        # Failed or stale: remove every trace so it can be ingested again.
        await self._vectors.delete_document(existing.id)
        await self._repo.delete(existing)
        await self._session.commit()
        logger.info("Removed previous failed ingestion", extra={"document_id": str(existing.id)})

    async def _prepare_chunks(
        self, extracted: ExtractedDocument, chunker: ChunkingStrategy
    ) -> list[PreparedChunk]:
        """Chunk each page separately (one page number per chunk) and check token limits."""
        raw: list[tuple[int | None, str]] = []
        for page in extracted.pages:
            raw.extend((page.page_number, text) for text in chunker.split(page.text))
        if not raw:
            raise EmptyDocumentError("The document produced no text chunks")

        token_counts = await asyncio.to_thread(self._embedder.count_tokens, [t for _, t in raw])
        limit = self._embedder.max_tokens
        oversized = [i for i, count in enumerate(token_counts) if count > limit]
        if oversized:
            raise TokenLimitExceededError(
                f"{len(oversized)} chunk(s) exceed the embedding model limit of {limit} tokens "
                f"and would be silently truncated. Reduce chunk_size.",
                {"max_tokens": limit, "largest_chunk_tokens": max(token_counts)},
            )
        return [
            PreparedChunk(
                chunk_id=uuid.uuid4(),
                index=index,
                page_number=page_number,
                text=text,
                content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                token_count=token_counts[index],
            )
            for index, (page_number, text) in enumerate(raw)
        ]

    async def _store_vectors(self, document: Document, chunks: list[PreparedChunk]) -> None:
        # Embed each distinct text only once (repeated headers/footers are common in PDFs).
        unique_texts = list(dict.fromkeys(chunk.text for chunk in chunks))
        vectors = await self._embedder.embed(unique_texts)
        by_text = dict(zip(unique_texts, vectors, strict=True))
        created_at = utc_now().isoformat()
        points = [
            VectorPoint(
                point_id=chunk.chunk_id,
                vector=by_text[chunk.text],
                payload={
                    "document_id": str(document.id),
                    "chunk_id": str(chunk.chunk_id),
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                    "file_name": document.file_name,
                    "page_number": chunk.page_number,
                    "chunking_strategy": document.chunking_strategy.value,
                    "created_at": created_at,
                },
            )
            for chunk in chunks
        ]
        await self._vectors.upsert(points)

    async def _rollback_ingestion(self, document: Document, error: Exception) -> None:
        """Compensate a failed ingestion: remove vectors, mark the record failed."""
        document_id = document.id  # read before rollback expires the ORM object
        log_extra = {"document_id": str(document_id)}
        logger.error(
            "Ingestion failed, rolling back", extra={**log_extra, "error": type(error).__name__}
        )
        await self._session.rollback()
        try:
            await self._vectors.delete_document(document_id)
        except AppError:
            logger.exception("Vector cleanup failed", extra=log_extra)
        try:
            stored = await self._repo.get(document_id)
            if stored is not None:
                await self._repo.mark_failed(stored, f"{type(error).__name__}: {error}")
                await self._session.commit()
        except SQLAlchemyError:
            await self._session.rollback()
            logger.exception("Could not mark document failed", extra=log_extra)
