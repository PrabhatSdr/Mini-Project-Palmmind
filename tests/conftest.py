"""Shared fixtures.

The default test environment is fully in-process so the suite runs anywhere:

* PostgreSQL -> SQLite (aiosqlite) with the same SQLAlchemy models,
* Redis      -> fakeredis (implements the Redis protocol in memory),
* Qdrant     -> qdrant-client's local in-memory mode (same API),
* Embeddings -> FakeEmbedder, LLM -> FakeLLM.

Tests under ``tests/integration`` use the real services instead.
"""

import datetime as dt
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import fakeredis
import pymupdf
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

import app.models
from app.core.config import Settings
from app.core.container import Container
from app.db.base import Base
from app.db.qdrant import ensure_collection
from app.db.session import create_session_factory
from app.main import create_app
from app.schemas.booking import BookingExtraction
from app.schemas.chat import Intent, IntentResult
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # A file database (not :memory:) so concurrent sessions get separate connections,
    # like they would with PostgreSQL.
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
        gemini_api_key=None,
        log_json=False,
        log_level="WARNING",
        retrieval_score_threshold=0.2,
    )


@pytest.fixture
async def container(settings: Settings) -> AsyncIterator[Container]:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    qdrant = AsyncQdrantClient(location=":memory:")
    await ensure_collection(qdrant, settings.qdrant_collection, settings.embedding_dimension)
    built = Container(
        settings=settings,
        engine=engine,
        session_factory=create_session_factory(engine),
        redis=fakeredis.FakeAsyncRedis(decode_responses=True),
        qdrant=qdrant,
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
    )
    yield built
    await built.aclose()


@pytest.fixture
def fake_llm(container: Container) -> FakeLLM:
    assert isinstance(container.llm, FakeLLM)
    return container.llm


@pytest.fixture
def fake_embedder(container: Container) -> FakeEmbedder:
    assert isinstance(container.embedder, FakeEmbedder)
    return container.embedder


@pytest.fixture
def app(settings: Settings, container: Container) -> FastAPI:
    async def factory(_: Settings) -> Container:
        return container

    application = create_app(settings, container_factory=factory)
    application.state.container = container  # ASGITransport does not run the lifespan
    return application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


# ---------------------------------------------------------------- helpers


POLICY_TEXT = """\
Company Leave Policy

Annual Leave. Every full-time employee receives 18 days of paid annual leave per calendar year.

Carry Forward. Employees may carry forward up to 5 unused annual leave days into the next year.

Recruitment Process. Recruitment consists of three stages: screening, technical interview \
and final interview with the hiring manager.
"""


def make_pdf(pages: list[str]) -> bytes:
    """Build a real PDF in memory with one text block per page."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data: bytes = document.tobytes()
    document.close()
    return data


async def upload(
    client: AsyncClient,
    content: bytes,
    file_name: str = "policy.txt",
    content_type: str = "text/plain",
    **form: Any,
) -> Any:
    data = {key: str(value) for key, value in form.items()}
    return await client.post(
        "/api/v1/documents/ingest", files={"file": (file_name, content, content_type)}, data=data
    )


def intent(kind: Intent, **booking: Any) -> IntentResult:
    return IntentResult(intent=kind, booking=BookingExtraction(**booking) if booking else None)


def kathmandu_today(settings: Settings) -> dt.date:
    return dt.datetime.now(settings.timezone).date()
