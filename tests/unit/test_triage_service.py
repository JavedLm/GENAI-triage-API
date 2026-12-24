import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import InternalServerError, RateLimitError

from genai_triage_api.core.config import Settings
from genai_triage_api.core.exceptions import LLMUpstreamError, RateLimitExceededError
from genai_triage_api.repositories.vector_store import InMemoryTFIDFStore
from genai_triage_api.schemas.documents import RetrievedChunk
from genai_triage_api.schemas.triage import LLMDecision, TriageRequest
from genai_triage_api.services.chunker import MarkdownChunker, load_markdown_directory
from genai_triage_api.services.llm_provider import MockLLMProvider, OpenAIProvider
from genai_triage_api.services.triage_service import TriageService


def _build_seeded_store() -> InMemoryTFIDFStore:
    store = InMemoryTFIDFStore()
    chunker = MarkdownChunker(chunk_size=500, chunk_overlap=80)
    for doc_id, chunks in load_markdown_directory(Path("data/knowledge_base"), chunker):
        store.add_chunks(doc_id, chunks)
    return store


async def test_single_triage_happy_path_with_mock_provider() -> None:
    store = _build_seeded_store()
    service = TriageService(
        document_store=store,
        llm_provider=MockLLMProvider(),
        settings=Settings(),
    )

    report = await service.triage_ticket(
        TriageRequest(
            ticket_text="Users are seeing HTTP 401 Unauthorized errors after JWT key rotation."
        ),
        request_id="req_happy",
    )

    assert report.request_id == "req_happy"
    assert report.severity == "high"
    assert report.category == "authentication"
    assert report.needs_human_review is False
    assert report.confidence >= 0.70
    assert any(c.document_id == "runbook_auth_jwt.md" for c in report.citations)
    assert report.latency_ms >= 0


async def test_guardrail_forces_human_review_on_low_confidence() -> None:
    class LowConfidenceProvider:
        async def generate_triage(
            self,
            ticket_text: str,
            retrieved_chunks: list[RetrievedChunk],
        ) -> LLMDecision:
            return LLMDecision(
                severity="high",
                category="authentication",
                root_cause_hypothesis="Possible JWT mismatch",
                recommended_actions=["Check JWKS cache"],
                cited_chunk_ids=[retrieved_chunks[0].chunk.chunk_id],
                confidence=0.62,
            )

    service = TriageService(
        document_store=_build_seeded_store(),
        llm_provider=LowConfidenceProvider(),
        settings=Settings(confidence_threshold=0.70),
    )

    report = await service.triage_ticket(
        TriageRequest(ticket_text="HTTP 401 Unauthorized after JWT signing key rotation")
    )

    assert report.confidence == 0.62
    assert report.needs_human_review is True


async def test_guardrail_forces_review_and_strips_fake_citations() -> None:
    class OverconfidentHallucinatingProvider:
        async def generate_triage(
            self,
            ticket_text: str,
            retrieved_chunks: list[RetrievedChunk],
        ) -> LLMDecision:
            return LLMDecision(
                severity="low",
                category="unknown",
                root_cause_hypothesis="Made up diagnosis",
                recommended_actions=["Do something"],
                cited_chunk_ids=["hallucinated_doc.md#99"],
                confidence=0.99,
            )

    service = TriageService(
        document_store=_build_seeded_store(),
        llm_provider=OverconfidentHallucinatingProvider(),
        settings=Settings(confidence_threshold=0.70, similarity_threshold=0.15),
    )

    report = await service.triage_ticket(
        TriageRequest(ticket_text="Office espresso machine is out of oat milk.")
    )

    assert report.citations == []
    assert report.needs_human_review is True


async def test_batch_triage_enforces_concurrency_limit_and_isolates_errors() -> None:
    active_calls = 0
    max_observed_active = 0

    class ConcurrencySpyProvider:
        async def generate_triage(
            self,
            ticket_text: str,
            retrieved_chunks: list[RetrievedChunk],
        ) -> LLMDecision:
            nonlocal active_calls, max_observed_active
            active_calls += 1
            max_observed_active = max(max_observed_active, active_calls)
            try:
                await asyncio.sleep(0.03)
                if "FAIL_ME" in ticket_text:
                    raise LLMUpstreamError("Simulated provider failure")
                return LLMDecision(
                    severity="medium",
                    category="database",
                    root_cause_hypothesis="Slow query",
                    recommended_actions=["Check pg_stat_statements"],
                    cited_chunk_ids=[c.chunk.chunk_id for c in retrieved_chunks[:1]],
                    confidence=0.85,
                )
            finally:
                active_calls -= 1

    service = TriageService(
        document_store=_build_seeded_store(),
        llm_provider=ConcurrencySpyProvider(),
        settings=Settings(max_concurrency=2),
    )

    tickets = [
        TriageRequest(ticket_id="T-1", ticket_text="PostgreSQL connection pool timeout"),
        TriageRequest(ticket_id="T-2", ticket_text="FAIL_ME broken upstream call"),
        TriageRequest(ticket_id="T-3", ticket_text="Database slow read queries"),
        TriageRequest(ticket_id="T-4", ticket_text="Redis cache eviction spike"),
        TriageRequest(ticket_id="T-5", ticket_text="Kubernetes pod OOMKilled"),
    ]

    batch_result = await service.triage_batch(tickets, request_id="req_batch")

    assert batch_result.request_id == "req_batch"
    assert batch_result.total == 5
    assert batch_result.succeeded == 4
    assert batch_result.failed == 1
    assert max_observed_active <= 2
    assert batch_result.results[1].status == "error"
    assert batch_result.results[1].ticket_id == "T-2"
    assert batch_result.results[1].report is None
    assert "Simulated provider failure" in (batch_result.results[1].error or "")
    assert batch_result.results[0].status == "success"
    assert batch_result.results[0].report is not None


def _make_completion(payload: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
    )


def _make_fake_client(side_effects: list[Any]) -> Any:
    calls = 0

    async def _create(**kwargs: Any) -> Any:
        nonlocal calls
        effect = side_effects[calls]
        calls += 1
        if isinstance(effect, BaseException):
            raise effect
        if callable(effect):
            return await effect()
        return effect

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )


def _make_error_response(status_code: int) -> Any:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return httpx.Response(status_code, request=req)


async def test_openai_provider_retries_on_5xx_then_succeeds() -> None:
    server_err = InternalServerError(
        "Temporary server error",
        response=_make_error_response(500),
        body=None,
    )
    valid_json = (
        '{"severity": "high", "category": "authentication", '
        '"root_cause_hypothesis": "JWKS cache stale", '
        '"recommended_actions": ["Flush JWKS cache"], '
        '"cited_chunk_ids": ["runbook_auth_jwt.md#0"], "confidence": 0.91}'
    )

    client = _make_fake_client([server_err, _make_completion(valid_json)])
    provider = OpenAIProvider(
        api_key="test-key",
        max_retries=2,
        retry_base_delay=0.01,
        client=client,
    )

    decision = await provider.generate_triage("401 errors", [])

    assert decision.severity == "high"
    assert decision.confidence == 0.91


async def test_openai_provider_maps_rate_limit_and_timeout_errors() -> None:
    rate_err = RateLimitError(
        "Rate limit hit",
        response=_make_error_response(429),
        body=None,
    )
    rate_provider = OpenAIProvider(
        api_key="test-key",
        max_retries=1,
        retry_base_delay=0.01,
        client=_make_fake_client([rate_err, rate_err]),
    )
    with pytest.raises(RateLimitExceededError):
        await rate_provider.generate_triage("ticket", [])

    async def _slow_call() -> Any:
        await asyncio.sleep(0.2)
        return _make_completion("{}")

    timeout_provider = OpenAIProvider(
        api_key="test-key",
        timeout_seconds=0.02,
        max_retries=0,
        client=_make_fake_client([_slow_call]),
    )
    with pytest.raises(LLMUpstreamError):
        await timeout_provider.generate_triage("ticket", [])
