"""Document ingestion schemas."""

import uuid

from pydantic import BaseModel, Field

from app.models.document import ChunkingStrategyName, DocumentStatus


class IngestedDocument(BaseModel):
    """Result of a successful ingestion."""

    document_id: uuid.UUID
    file_name: str
    file_type: str
    file_size: int
    chunking_strategy: ChunkingStrategyName
    chunk_size: int
    chunk_overlap: int
    total_chunks: int = Field(ge=0)
    page_count: int | None
    embedding_model: str
    status: DocumentStatus
