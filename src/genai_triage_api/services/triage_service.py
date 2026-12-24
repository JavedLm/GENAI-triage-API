import asyncio
import logging
import time
import uuid

from genai_triage_api.core.config import Settings
from genai_triage_api.core.logging import get_request_id
from genai_triage_api.repositories.base import DocumentStore
from genai_triage_api.schemas.documents import RetrievedChunk
from genai_triage_api.schemas.triage import (
    BatchTriageItemResult,
    BatchTriageResponse,
    Citation,
    TriageReport,
    TriageRequest,
)
from genai_triage_api.services.llm_provider import LLMProvider

logger = logging.getLogger(__name__)


class TriageService:
    """Coordinates retrieval, async LLM triage, guardrails, and bounded batch execution."""

    def __init__(
        self,
        document_store: DocumentStore,
        llm_provider: LLMProvider,
        settings: Settings,
    ) -> None:
        self._document_store = document_store
        self._llm_provider = llm_provider
        self._settings = settings

    async def triage_ticket(
        self,
        request: TriageRequest,
        request_id: str | None = None,
    ) -> TriageReport:
        """Retrieve relevant context, invoke the LLM, and enforce deterministic guardrails."""
        start = time.perf_counter()
        resolved_request_id = self._resolve_request_id(request_id)

        retrieved_chunks = self._document_store.search(request.ticket_text, top_k=request.top_k)
        decision = await self._llm_provider.generate_triage(
            ticket_text=request.ticket_text,
            retrieved_chunks=retrieved_chunks,
        )

        citations = self._build_grounded_citations(decision.cited_chunk_ids, retrieved_chunks)
        has_strong_match = any(
            item.score >= self._settings.similarity_threshold for item in retrieved_chunks
        )
        needs_human_review = (
            decision.confidence < self._settings.confidence_threshold or not has_strong_match
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        logger.info(
            "Triaged ticket severity=%s confidence=%.2f review=%s latency_ms=%d",
            decision.severity,
            decision.confidence,
            needs_human_review,
            latency_ms,
        )

        return TriageReport(
            request_id=resolved_request_id,
            severity=decision.severity,
            category=decision.category,
            root_cause_hypothesis=decision.root_cause_hypothesis,
            recommended_actions=decision.recommended_actions,
            citations=citations,
            confidence=decision.confidence,
            needs_human_review=needs_human_review,
            latency_ms=latency_ms,
        )

    async def triage_batch(
        self,
        tickets: list[TriageRequest],
        request_id: str | None = None,
    ) -> BatchTriageResponse:
        """Process multiple tickets concurrently with semaphore throttling and error isolation."""
        batch_request_id = self._resolve_request_id(request_id)
        semaphore = asyncio.Semaphore(self._settings.max_concurrency)

        async def _run_item(index: int, ticket: TriageRequest) -> TriageReport:
            async with semaphore:
                item_request_id = f"{batch_request_id}_{index}"
                return await self.triage_ticket(ticket, request_id=item_request_id)

        tasks = [_run_item(index, ticket) for index, ticket in enumerate(tickets)]
        raw_outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        results: list[BatchTriageItemResult] = []
        succeeded = 0
        failed = 0

        for index, (ticket, outcome) in enumerate(zip(tickets, raw_outcomes, strict=True)):
            if isinstance(outcome, BaseException):
                failed += 1
                results.append(
                    BatchTriageItemResult(
                        index=index,
                        ticket_id=ticket.ticket_id,
                        status="error",
                        report=None,
                        error=str(outcome),
                    )
                )
            else:
                succeeded += 1
                results.append(
                    BatchTriageItemResult(
                        index=index,
                        ticket_id=ticket.ticket_id,
                        status="success",
                        report=outcome,
                        error=None,
                    )
                )

        return BatchTriageResponse(
            request_id=batch_request_id,
            total=len(tickets),
            succeeded=succeeded,
            failed=failed,
            results=results,
        )

    def _build_grounded_citations(
        self,
        cited_chunk_ids: list[str],
        retrieved_chunks: list[RetrievedChunk],
    ) -> list[Citation]:
        """Keep only citations that actually exist in the retrieved context chunks."""
        chunk_map = {item.chunk.chunk_id: item for item in retrieved_chunks}
        seen: set[str] = set()
        citations: list[Citation] = []

        for chunk_id in cited_chunk_ids:
            if chunk_id in chunk_map and chunk_id not in seen:
                seen.add(chunk_id)
                matched = chunk_map[chunk_id]
                citations.append(
                    Citation(
                        document_id=matched.chunk.document_id,
                        chunk_id=matched.chunk.chunk_id,
                        relevance_score=matched.score,
                    )
                )

        return citations

    def _resolve_request_id(self, explicit_request_id: str | None) -> str:
        if explicit_request_id:
            return explicit_request_id
        ctx_id = get_request_id()
        if ctx_id and ctx_id != "-":
            return ctx_id
        return f"req_{uuid.uuid4().hex[:12]}"
