"""FastAPI dependency providers (dependency injection wiring)."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.container import Container
from app.services.booking_service import BookingService
from app.services.chat_service import ChatService
from app.services.extraction_service import ExtractionService
from app.services.ingestion_service import IngestionService
from app.services.intent_service import IntentService
from app.services.memory_service import MemoryService
from app.services.rag_service import RagService
from app.services.retrieval_service import RetrievalService
from app.services.vector_service import VectorService


def get_container(request: Request) -> Container:
    """Return the resources created during application startup."""
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


async def get_db_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    """Yield one database session per request and always close it."""
    async with container.session_factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_db_session)]


def get_vector_service(container: ContainerDep) -> VectorService:
    settings = container.settings
    return VectorService(
        container.qdrant, settings.qdrant_collection, settings.qdrant_upsert_batch_size
    )


VectorServiceDep = Annotated[VectorService, Depends(get_vector_service)]


def get_ingestion_service(
    container: ContainerDep, session: SessionDep, vectors: VectorServiceDep
) -> IngestionService:
    return IngestionService(
        session=session,
        settings=container.settings,
        extractor=ExtractionService(),
        embedder=container.embedder,
        vectors=vectors,
    )


def get_chat_service(
    container: ContainerDep, session: SessionDep, vectors: VectorServiceDep
) -> ChatService:
    settings = container.settings
    retrieval = RetrievalService(
        session=session,
        embedder=container.embedder,
        vectors=vectors,
        top_k=settings.retrieval_top_k,
        score_threshold=settings.retrieval_score_threshold,
    )
    memory = MemoryService(
        container.redis,
        ttl_seconds=settings.chat_history_ttl_seconds,
        max_messages=settings.chat_max_messages,
        window=settings.chat_history_window,
    )
    return ChatService(
        memory=memory,
        intents=IntentService(container.llm),
        rag=RagService(container.llm, retrieval),
        booking=BookingService(session, settings),
        llm=container.llm,
    )


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
