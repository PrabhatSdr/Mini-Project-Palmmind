"""Qdrant client factory and collection bootstrap."""

import logging

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from app.core.config import Settings

logger = logging.getLogger(__name__)


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Create an async Qdrant client from settings."""
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return AsyncQdrantClient(
        url=settings.qdrant_url, api_key=api_key, timeout=settings.qdrant_timeout_seconds
    )


async def ensure_collection(client: AsyncQdrantClient, name: str, vector_size: int) -> None:
    """Create the collection if missing and validate its vector configuration.

    Args:
        client: Connected Qdrant client.
        name: Collection name.
        vector_size: Expected embedding dimension (384 for all-MiniLM-L6-v2).

    Raises:
        RuntimeError: If an existing collection has a different dimension or
            distance metric, which would make every search meaningless.
    """
    if not await client.collection_exists(name):
        await client.create_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(size=vector_size, distance=qm.Distance.COSINE),
        )
        logger.info("Created Qdrant collection", extra={"collection": name, "size": vector_size})
    else:
        info = await client.get_collection(name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, qm.VectorParams):
            raise RuntimeError(f"Collection '{name}' uses named vectors; expected a single vector")
        if vectors.size != vector_size or vectors.distance != qm.Distance.COSINE:
            raise RuntimeError(
                f"Collection '{name}' has size={vectors.size}, distance={vectors.distance}; "
                f"expected size={vector_size}, distance=Cosine"
            )
    # Payload index makes document_id filtering fast. Creating it is idempotent.
    await client.create_payload_index(
        collection_name=name,
        field_name="document_id",
        field_schema=qm.PayloadSchemaType.KEYWORD,
    )
