from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from genai_triage_api.core.config import Settings
from genai_triage_api.main import create_app


@pytest.fixture
def test_app() -> FastAPI:
    """Create an isolated FastAPI app instance configured with MockLLMProvider."""
    settings = Settings(
        llm_provider="mock",
        auto_seed_knowledge_base=True,
        knowledge_base_dir="data/knowledge_base",
    )
    return create_app(settings=settings)


@pytest.fixture
async def async_client(test_app: FastAPI) -> AsyncIterator[AsyncClient]:
    """Provide an AsyncClient running with full FastAPI lifespan startup and shutdown."""
    async with (
        test_app.router.lifespan_context(test_app),
        AsyncClient(
            transport=ASGITransport(app=test_app),
            base_url="http://test",
        ) as client,
    ):
        yield client
