"""Application wiring: lifespan, health probe, OpenAPI surface."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.container import Container
from app.main import create_app


async def test_lifespan_builds_and_closes_container(
    settings: Settings, container: Container
) -> None:
    built: list[Container] = []

    async def factory(_: Settings) -> Container:
        built.append(container)
        return container

    app = create_app(settings, container_factory=factory)
    async with app.router.lifespan_context(app):
        assert app.state.container is container
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            response = await client.get("/health")
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "checks": {"postgres": "ok", "redis": "ok", "qdrant": "ok"},
            }
            assert "X-Request-ID" in response.headers
    assert built == [container]


async def test_only_two_business_endpoints(client: AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()
    business = {path for path in schema["paths"] if path.startswith("/api/")}
    assert business == {"/api/v1/documents/ingest", "/api/v1/chat"}
    assert set(schema["paths"]["/api/v1/documents/ingest"]) == {"post"}
    assert set(schema["paths"]["/api/v1/chat"]) == {"post"}


async def test_health_reports_degraded_dependency(
    client: AsyncClient, container: Container
) -> None:
    from redis.asyncio import Redis

    await container.redis.aclose()
    container.redis = Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.2)
    response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["checks"]["redis"] == "unavailable"
