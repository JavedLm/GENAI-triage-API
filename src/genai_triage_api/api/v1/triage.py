from fastapi import APIRouter, status

from genai_triage_api.api.deps import TriageServiceDep
from genai_triage_api.schemas.triage import (
    BatchTriageRequest,
    BatchTriageResponse,
    TriageReport,
    TriageRequest,
)

router = APIRouter(prefix="/triage", tags=["triage"])


@router.post(
    "",
    response_model=TriageReport,
    status_code=status.HTTP_200_OK,
    summary="Triage a single support or incident ticket",
)
async def triage_single(
    payload: TriageRequest,
    triage_service: TriageServiceDep,
) -> TriageReport:
    """Retrieve relevant runbook chunks and generate a validated JSON triage report."""
    return await triage_service.triage_ticket(payload)


@router.post(
    "/batch",
    response_model=BatchTriageResponse,
    status_code=status.HTTP_200_OK,
    summary="Concurrently triage up to 20 tickets",
)
async def triage_batch(
    payload: BatchTriageRequest,
    triage_service: TriageServiceDep,
) -> BatchTriageResponse:
    """Process a batch of tickets concurrently with semaphore limits and error isolation."""
    return await triage_service.triage_batch(payload.tickets)
