"""Integration tests against real PostgreSQL, Redis and Qdrant.

Start the databases (``docker compose up -d postgres redis qdrant``), run the
migrations, then::

    INTEGRATION_DATABASE_URL=postgresql+asyncpg://palmmind:palmmind@localhost:5432/palmmind
    INTEGRATION_REDIS_URL=redis://localhost:6379/15
    INTEGRATION_QDRANT_URL=http://localhost:6333
    pytest -m integration

Tests are skipped when these variables are not set.
"""

import asyncio
import datetime as dt
import os
import uuid
from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import delete, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.qdrant import ensure_collection
from app.db.session import create_session_factory
from app.models.booking import BookingStatus, InterviewBooking
from app.services.memory_service import MemoryService
from app.services.vector_service import VectorPoint, VectorService

DATABASE_URL = os.getenv("INTEGRATION_DATABASE_URL")
REDIS_URL = os.getenv("INTEGRATION_REDIS_URL")
QDRANT_URL = os.getenv("INTEGRATION_QDRANT_URL")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (DATABASE_URL and REDIS_URL and QDRANT_URL),
        reason="INTEGRATION_* environment variables not set",
    ),
]


@pytest.fixture
async def session_factory() -> AsyncIterator:
    assert DATABASE_URL
    engine = create_async_engine(DATABASE_URL)
    factory = create_session_factory(engine)
    yield factory
    async with factory() as session:
        await session.execute(
            delete(InterviewBooking).where(InterviewBooking.session_id == "itest")
        )
        await session.commit()
    await engine.dispose()


async def test_migrations_applied(session_factory) -> None:
    async with session_factory() as session:
        tables = set(
            (
                await session.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            ).scalars()
        )
    assert {"documents", "document_chunks", "interview_bookings", "alembic_version"} <= tables


async def test_partial_unique_index_blocks_concurrent_slot(session_factory) -> None:
    slot = dt.datetime(2035, 1, 1, 4, 15, tzinfo=dt.UTC)

    async def insert(email: str) -> bool:
        async with session_factory() as session:
            session.add(
                InterviewBooking(
                    id=uuid.uuid4(),
                    full_name="Test User",
                    email=email,
                    scheduled_at=slot,
                    duration_minutes=30,
                    timezone="Asia/Kathmandu",
                    status=BookingStatus.CONFIRMED,
                    session_id="itest",
                )
            )
            try:
                await session.commit()
                return True
            except IntegrityError:
                await session.rollback()
                return False

    results = await asyncio.gather(insert("a@example.com"), insert("b@example.com"))
    assert sorted(results) == [False, True]


async def test_redis_memory_roundtrip() -> None:
    assert REDIS_URL
    redis = Redis.from_url(REDIS_URL, decode_responses=True)
    memory = MemoryService(redis, ttl_seconds=60, max_messages=10, window=10)
    session_id = f"itest-{uuid.uuid4()}"
    assert await memory.save_turn(session_id, "hi", "hello", None)
    state = await memory.load(session_id)
    assert [m.content for m in state.history] == ["hi", "hello"]
    assert 0 < await memory.get_ttl(session_id) <= 60
    await redis.delete(f"chat:{session_id}:messages")
    await redis.aclose()


async def test_qdrant_collection_and_search() -> None:
    assert QDRANT_URL
    client = AsyncQdrantClient(url=QDRANT_URL)
    collection = f"itest_{uuid.uuid4().hex[:8]}"
    try:
        await ensure_collection(client, collection, 4)
        await ensure_collection(client, collection, 4)  # idempotent
        with pytest.raises(RuntimeError, match="expected size=8"):
            await ensure_collection(client, collection, 8)

        service = VectorService(client, collection, batch_size=2)
        document_id = uuid.uuid4()
        await service.upsert(
            [
                VectorPoint(
                    uuid.uuid4(), [1, 0, 0, 0], {"document_id": str(document_id), "text": "a"}
                ),
                VectorPoint(
                    uuid.uuid4(), [0, 1, 0, 0], {"document_id": str(document_id), "text": "b"}
                ),
            ]
        )
        hits = await service.search([1, 0.1, 0, 0], limit=5, score_threshold=0.5)
        assert [h.payload["text"] for h in hits] == ["a"]
        await service.delete_document(document_id)
        assert await service.count_document_points(document_id) == 0
    finally:
        await client.delete_collection(collection)
        await client.close()
