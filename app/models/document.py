"""Document metadata model."""

import enum
import uuid
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, CheckConstraint, Enum, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.chunk import DocumentChunk


class DocumentStatus(enum.StrEnum):
    """Lifecycle of an ingested document."""

    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class FileType(enum.StrEnum):
    """Supported upload formats."""

    PDF = "pdf"
    TXT = "txt"


class ChunkingStrategyName(enum.StrEnum):
    """Selectable chunking strategies."""

    FIXED = "fixed"
    RECURSIVE = "recursive"


def _enum_column(enum_cls: type[enum.StrEnum], name: str) -> Enum:
    # Stored as VARCHAR + CHECK constraint: portable and easy to migrate.
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=20,
        values_callable=lambda members: [m.value for m in members],
        validate_strings=True,
    )


class Document(TimestampMixin, Base):
    """An uploaded document and its ingestion parameters.

    Chunk text and vectors live in Qdrant; this table is the system of record
    for *what* was ingested, *how*, and whether ingestion succeeded.
    """

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("file_size > 0", name="file_size_positive"),
        CheckConstraint("chunk_size > 0", name="chunk_size_positive"),
        CheckConstraint(
            "chunk_overlap >= 0 AND chunk_overlap < chunk_size", name="chunk_overlap_valid"
        ),
        CheckConstraint("total_chunks >= 0", name="total_chunks_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[FileType] = mapped_column(_enum_column(FileType, "file_type"), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    chunking_strategy: Mapped[ChunkingStrategyName] = mapped_column(
        _enum_column(ChunkingStrategyName, "chunking_strategy"), nullable=False
    )
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[DocumentStatus] = mapped_column(
        _enum_column(DocumentStatus, "document_status"),
        nullable=False,
        default=DocumentStatus.PROCESSING,
        index=True,
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
