import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from genai_triage_api.api.deps import build_llm_provider
from genai_triage_api.api.v1.documents import router as documents_router
from genai_triage_api.api.v1.health import router as health_router
from genai_triage_api.api.v1.triage import router as triage_router
from genai_triage_api.core.config import Settings, get_settings
from genai_triage_api.core.exceptions import register_exception_handlers
from genai_triage_api.core.logging import configure_logging, request_id_middleware
from genai_triage_api.repositories.vector_store import InMemoryTFIDFStore
from genai_triage_api.services.chunker import MarkdownChunker, load_markdown_directory

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    chunker = MarkdownChunker(
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    document_store = InMemoryTFIDFStore()
    llm_provider = build_llm_provider(active_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        if active_settings.auto_seed_knowledge_base:
            kb_path = Path(active_settings.knowledge_base_dir)
            loaded = load_markdown_directory(kb_path, chunker)
            for doc_id, chunks in loaded:
                document_store.add_chunks(doc_id, chunks)
            logger.info(
                "Startup seeded %d documents (%d chunks) from %s",
                len(loaded),
                document_store.total_chunks(),
                kb_path,
            )
        yield
        logger.info("Shutting down %s", active_settings.app_name)

    app = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        lifespan=lifespan,
    )

    app.state.settings = active_settings
    app.state.chunker = chunker
    app.state.document_store = document_store
    app.state.llm_provider = llm_provider

    app.middleware("http")(request_id_middleware)
    register_exception_handlers(app)

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(documents_router, prefix="/api/v1")
    app.include_router(triage_router, prefix="/api/v1")

    return app


app = create_app()
