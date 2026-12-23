"""Document ingestion API tests (POST /api/v1/documents/ingest)."""

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select

from app.core.container import Container
from app.core.exceptions import VectorStoreError
from app.models.chunk import DocumentChunk
from app.models.document import Document, DocumentStatus
from app.services.vector_service import VectorService
from tests.conftest import POLICY_TEXT, make_pdf, upload
from tests.fakes import FakeEmbedder


def _vectors(container: Container) -> VectorService:
    return VectorService(container.qdrant, container.settings.qdrant_collection, 64)


async def _db_counts(container: Container) -> tuple[int, int]:
    async with container.session_factory() as session:
        documents = await session.scalar(select(func.count()).select_from(Document))
        chunks = await session.scalar(select(func.count()).select_from(DocumentChunk))
    return int(documents or 0), int(chunks or 0)


async def test_valid_txt_upload(client: AsyncClient, container: Container) -> None:
    response = await upload(
        client,
        POLICY_TEXT.encode(),
        chunking_strategy="recursive",
        chunk_size=200,
        chunk_overlap=20,
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["success"] is True
    assert body["message"] == "Document ingested successfully"
    data = body["data"]
    assert data["file_name"] == "policy.txt"
    assert data["chunking_strategy"] == "recursive"
    assert data["embedding_model"] == "all-MiniLM-L6-v2"
    assert data["status"] == "completed"
    assert data["total_chunks"] > 1

    document_id = uuid.UUID(data["document_id"])
    assert await _vectors(container).count_document_points(document_id) == data["total_chunks"]
    assert await _db_counts(container) == (1, data["total_chunks"])

    # Vector payload carries every required field.
    points, _ = await container.qdrant.scroll(container.settings.qdrant_collection, limit=1)
    payload = points[0].payload or {}
    assert set(payload) >= {
        "document_id",
        "chunk_id",
        "chunk_index",
        "text",
        "file_name",
        "page_number",
        "chunking_strategy",
        "created_at",
    }
    assert payload["chunk_id"] == str(points[0].id)


async def test_valid_pdf_upload_keeps_page_numbers(
    client: AsyncClient, container: Container
) -> None:
    pdf = make_pdf(["Annual leave is 18 days per year.", "Salaries are paid monthly."])
    response = await upload(
        client,
        pdf,
        file_name="handbook.pdf",
        content_type="application/pdf",
        chunking_strategy="fixed",
        chunk_size=100,
        chunk_overlap=10,
    )
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert data["page_count"] == 2
    assert data["chunking_strategy"] == "fixed"
    points, _ = await container.qdrant.scroll(container.settings.qdrant_collection, limit=10)
    assert sorted({p.payload["page_number"] for p in points if p.payload}) == [1, 2]


async def test_defaults_are_applied(client: AsyncClient) -> None:
    response = await upload(client, POLICY_TEXT.encode())
    data = response.json()["data"]
    assert (data["chunk_size"], data["chunk_overlap"], data["chunking_strategy"]) == (
        500,
        50,
        "recursive",
    )


async def test_invalid_file_type(client: AsyncClient) -> None:
    response = await upload(
        client, b"data", file_name="report.docx", content_type="application/msword"
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_file"


async def test_fake_pdf_rejected(client: AsyncClient) -> None:
    response = await upload(client, b"hello", file_name="x.pdf", content_type="application/pdf")
    assert response.status_code == 422
    assert "not a valid PDF" in response.json()["error"]["message"]


async def test_empty_document(client: AsyncClient) -> None:
    response = await upload(client, b"   \n  ")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"


async def test_file_too_large(client: AsyncClient, container: Container) -> None:
    big = b"a " * (container.settings.max_upload_size_bytes // 2 + 10)
    response = await upload(client, big)
    assert response.status_code == 413


async def test_duplicate_document(client: AsyncClient, fake_embedder: FakeEmbedder) -> None:
    first = await upload(client, POLICY_TEXT.encode())
    assert first.status_code == 201
    embedded_before = len(fake_embedder.embedded_texts)

    second = await upload(client, POLICY_TEXT.encode(), file_name="renamed.txt")
    assert second.status_code == 409
    error = second.json()["error"]
    assert error["code"] == "duplicate_document"
    assert error["details"]["document_id"] == first.json()["data"]["document_id"]
    assert len(fake_embedder.embedded_texts) == embedded_before  # no wasted embedding work


async def test_invalid_chunk_parameters(client: AsyncClient) -> None:
    overlap_too_big = await upload(client, POLICY_TEXT.encode(), chunk_size=100, chunk_overlap=100)
    assert overlap_too_big.status_code == 422
    assert overlap_too_big.json()["error"]["code"] == "invalid_chunking_parameters"

    too_small = await upload(client, POLICY_TEXT.encode(), chunk_size=10)
    assert too_small.status_code == 422
    assert too_small.json()["error"]["code"] == "validation_error"

    too_large = await upload(client, POLICY_TEXT.encode(), chunk_size=50_000)
    assert too_large.status_code == 422

    bad_strategy = await upload(client, POLICY_TEXT.encode(), chunking_strategy="semantic")
    assert bad_strategy.status_code == 422


async def test_token_limit_prevents_silent_truncation(
    client: AsyncClient, fake_embedder: FakeEmbedder
) -> None:
    long_text = " ".join(f"word{i}" for i in range(400)).encode()
    response = await upload(client, long_text, chunk_size=2000, chunk_overlap=0)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "token_limit_exceeded"
    assert fake_embedder.embedded_texts == []


async def test_identical_chunks_embedded_once(
    client: AsyncClient, fake_embedder: FakeEmbedder
) -> None:
    repeated = "\n\n".join(["Confidential footer text."] * 5 + ["Unique content paragraph."])
    response = await upload(client, repeated.encode(), chunk_size=50, chunk_overlap=0)
    assert response.status_code == 201
    assert response.json()["data"]["total_chunks"] == 6
    assert len(fake_embedder.embedded_texts) == 2


async def test_vector_failure_rolls_back(
    client: AsyncClient, container: Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken_upsert(self: VectorService, points: object) -> None:
        raise VectorStoreError("Failed to store vectors in Qdrant")

    with monkeypatch.context() as patch:
        patch.setattr(VectorService, "upsert", broken_upsert)
        response = await upload(client, POLICY_TEXT.encode())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "vector_store_unavailable"
    async with container.session_factory() as session:
        document = (await session.execute(select(Document))).scalar_one()
        assert document.status is DocumentStatus.FAILED
        assert document.error_message
    assert (await _db_counts(container))[1] == 0  # no chunk rows
    assert await _vectors(container).count_document_points(document.id) == 0  # no orphans

    # A failed document can be re-uploaded successfully.
    retry = await upload(client, POLICY_TEXT.encode())
    assert retry.status_code == 201
    assert await _db_counts(container) == (1, retry.json()["data"]["total_chunks"])


async def test_db_failure_after_vector_upsert_removes_vectors(
    client: AsyncClient, container: Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vectors are already in Qdrant when PostgreSQL fails: they must be deleted."""
    from sqlalchemy.exc import OperationalError

    from app.repositories.document_repository import DocumentRepository

    async def broken_add_chunks(self: DocumentRepository, chunks: object) -> None:
        raise OperationalError("INSERT", {}, Exception("connection lost"))

    with monkeypatch.context() as patch:
        patch.setattr(DocumentRepository, "add_chunks", broken_add_chunks)
        response = await upload(client, POLICY_TEXT.encode())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "ingestion_failed"
    count = await container.qdrant.count(container.settings.qdrant_collection, exact=True)
    assert count.count == 0


async def test_embedding_failure_rolls_back(
    client: AsyncClient, container: Container, fake_embedder: FakeEmbedder
) -> None:
    fake_embedder.fail = True
    response = await upload(client, POLICY_TEXT.encode())
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "embedding_failed"
    async with container.session_factory() as session:
        document = (await session.execute(select(Document))).scalar_one()
    assert document.status is DocumentStatus.FAILED
