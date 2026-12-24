from httpx import ASGITransport, AsyncClient

from genai_triage_api.core.config import Settings
from genai_triage_api.main import create_app


async def test_health_smoke() -> None:
    app = create_app(settings=Settings(llm_provider="mock"))
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["provider_mode"] == "mock"
