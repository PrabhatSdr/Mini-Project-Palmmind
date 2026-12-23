"""Process-wide resources created once at startup and closed at shutdown."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.qdrant import create_qdrant_client, ensure_collection
from app.db.redis import create_redis_client
from app.db.session import create_engine, create_session_factory
from app.services.embedding_service import Embedder, SentenceTransformerEmbedder
from app.services.llm_service import GeminiLLMService, LLMClient, UnconfiguredLLMService

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class Container:
    """Holds long-lived clients so they are shared, not recreated per request."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    qdrant: AsyncQdrantClient
    embedder: Embedder
    llm: LLMClient

    async def aclose(self) -> None:
        """Release connections and pools."""
        await self.redis.aclose()
        await self.qdrant.close()
        await self.engine.dispose()


async def _retry(
    name: str, operation: Callable[[], Awaitable[T]], attempts: int = 10, delay: float = 2.0
) -> T:
    """Retry a startup step so the API tolerates dependencies that start slowly."""
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except Exception:
            if attempt == attempts:
                raise
            logger.warning(f"{name} not ready, retrying", extra={"attempt": attempt})
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable")


async def build_container(settings: Settings) -> Container:
    """Create and verify every external dependency.

    The embedding model is loaded in a worker thread so the event loop is
    not blocked while weights are read from disk (or downloaded).
    """
    engine = create_engine(settings)
    redis = create_redis_client(settings)
    qdrant = create_qdrant_client(settings)

    await _retry(
        "Qdrant",
        lambda: ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dimension),
    )
    embedder = await asyncio.to_thread(
        SentenceTransformerEmbedder,
        settings.embedding_model_name,
        settings.embedding_dimension,
        settings.embedding_batch_size,
        settings.embedding_device,
    )
    llm: LLMClient
    if settings.gemini_api_key and settings.gemini_api_key.get_secret_value():
        llm = GeminiLLMService(settings)
    else:
        logger.warning("GEMINI_API_KEY not set: chat endpoint will return 503")
        llm = UnconfiguredLLMService()

    return Container(
        settings=settings,
        engine=engine,
        session_factory=create_session_factory(engine),
        redis=redis,
        qdrant=qdrant,
        embedder=embedder,
        llm=llm,
    )
