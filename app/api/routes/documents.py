"""API 1: document ingestion."""

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status

from app.api.dependencies import ContainerDep, IngestionServiceDep
from app.models.document import ChunkingStrategyName
from app.schemas.common import ApiResponse
from app.schemas.document import IngestedDocument

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/ingest",
    status_code=status.HTTP_201_CREATED,
    response_model=ApiResponse[IngestedDocument],
    summary="Upload a PDF or TXT document and index it for retrieval",
    responses={
        409: {"description": "Duplicate document"},
        413: {"description": "File too large"},
        422: {"description": "Invalid file or chunking parameters"},
        503: {"description": "Vector store or database unavailable"},
    },
)
async def ingest_document(
    service: IngestionServiceDep,
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[
        ChunkingStrategyName, Form(description="'fixed' or 'recursive'")
    ] = ChunkingStrategyName.RECURSIVE,
    chunk_size: Annotated[
        int | None, Form(ge=50, description="Max characters per chunk (default from settings)")
    ] = None,
    chunk_overlap: Annotated[
        int | None, Form(ge=0, description="Characters shared by adjacent chunks")
    ] = None,
) -> ApiResponse[IngestedDocument]:
    """Validate, extract, chunk, embed and store a document."""
    settings = container.settings
    document = await service.ingest(
        upload=file,
        strategy=chunking_strategy,
        chunk_size=chunk_size if chunk_size is not None else settings.default_chunk_size,
        chunk_overlap=chunk_overlap
        if chunk_overlap is not None
        else settings.default_chunk_overlap,
    )
    return ApiResponse(message="Document ingested successfully", data=document)
