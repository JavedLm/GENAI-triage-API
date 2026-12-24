from typing import Annotated

from fastapi import Depends, Request

from genai_triage_api.core.config import Settings, get_settings
from genai_triage_api.repositories.base import DocumentStore
from genai_triage_api.services.chunker import MarkdownChunker
from genai_triage_api.services.llm_provider import (
    LLMProvider,
    MockLLMProvider,
    OpenAIProvider,
)
from genai_triage_api.services.triage_service import TriageService


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLMProvider implementation."""
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when LLM_PROVIDER is 'openai'.")
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    return MockLLMProvider()


def get_app_settings(request: Request) -> Settings:
    """Return the active application settings."""
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings if settings is not None else get_settings()


def get_chunker(request: Request) -> MarkdownChunker:
    """Return the shared MarkdownChunker attached to application state."""
    chunker: MarkdownChunker = request.app.state.chunker
    return chunker


def get_document_store(request: Request) -> DocumentStore:
    """Return the active DocumentStore implementation."""
    store: DocumentStore = request.app.state.document_store
    return store


def get_llm_provider(request: Request) -> LLMProvider:
    """Return the active LLMProvider implementation."""
    provider: LLMProvider = request.app.state.llm_provider
    return provider


def get_triage_service(
    document_store: Annotated[DocumentStore, Depends(get_document_store)],
    llm_provider: Annotated[LLMProvider, Depends(get_llm_provider)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> TriageService:
    """Construct a TriageService from injected dependencies."""
    return TriageService(
        document_store=document_store,
        llm_provider=llm_provider,
        settings=settings,
    )


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
ChunkerDep = Annotated[MarkdownChunker, Depends(get_chunker)]
DocumentStoreDep = Annotated[DocumentStore, Depends(get_document_store)]
TriageServiceDep = Annotated[TriageService, Depends(get_triage_service)]
