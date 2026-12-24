from fastapi import APIRouter

from genai_triage_api.api.deps import DocumentStoreDep, SettingsDep
from genai_triage_api.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health and readiness check",
)
async def health_check(
    settings: SettingsDep,
    document_store: DocumentStoreDep,
) -> HealthResponse:
    """Return liveness status, active LLM provider mode, and indexed chunk counts."""
    documents = document_store.list_documents()
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        provider_mode=settings.llm_provider,
        loaded_documents=len(documents),
        loaded_chunks=document_store.total_chunks(),
    )
