from fastapi import FastAPI
from httpx import AsyncClient

from genai_triage_api.api.deps import get_llm_provider
from genai_triage_api.core.exceptions import LLMUpstreamError
from genai_triage_api.schemas.documents import RetrievedChunk
from genai_triage_api.schemas.triage import LLMDecision


async def test_health_endpoint_reports_seeded_knowledge_base(async_client: AsyncClient) -> None:
    response = await async_client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.headers["X-Request-ID"].startswith("req_")
    body = response.json()
    assert body["status"] == "ok"
    assert body["provider_mode"] == "mock"
    assert body["loaded_documents"] >= 12
    assert body["loaded_chunks"] >= 12


async def test_ingest_and_list_documents_endpoints(async_client: AsyncClient) -> None:
    ingest_res = await async_client.post(
        "/api/v1/documents/ingest",
        json={
            "document_id": "runbook_custom_vpn.md",
            "content": (
                "# Corporate VPN Split-Tunnel Issues\n\n"
                "## Root Cause\nDNS search domains fail to propagate after VPN reconnect.\n\n"
                "## Resolution Steps\n1. Flush the local DNS resolver cache."
            ),
            "metadata": {"team": "networking"},
        },
    )

    assert ingest_res.status_code == 201
    ingest_body = ingest_res.json()
    assert ingest_body["document_id"] == "runbook_custom_vpn.md"
    assert ingest_body["chunks_created"] >= 1

    list_res = await async_client.get("/api/v1/documents")
    assert list_res.status_code == 200
    list_body = list_res.json()
    doc_ids = [doc["document_id"] for doc in list_body["documents"]]
    assert "runbook_custom_vpn.md" in doc_ids
    assert list_body["total_documents"] == len(doc_ids)


async def test_ingest_rejects_blank_payload_with_422(async_client: AsyncClient) -> None:
    response = await async_client.post(
        "/api/v1/documents/ingest",
        json={"document_id": "   ", "content": "Valid text"},
    )
    assert response.status_code == 422


async def test_single_triage_endpoint_returns_validated_report(async_client: AsyncClient) -> None:
    response = await async_client.post(
        "/api/v1/triage",
        headers={"X-Request-ID": "req_e2e_jwt"},
        json={
            "ticket_id": "INC-401",
            "ticket_text": "Customers are seeing HTTP 401 Unauthorized after JWT key rotation.",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req_e2e_jwt"
    body = response.json()
    assert body["request_id"] == "req_e2e_jwt"
    assert body["severity"] == "high"
    assert body["category"] == "authentication"
    assert body["needs_human_review"] is False
    assert any(c["document_id"] == "runbook_auth_jwt.md" for c in body["citations"])


async def test_batch_triage_endpoint_with_dependency_override(
    test_app: FastAPI,
    async_client: AsyncClient,
) -> None:
    class PartialFailureProvider:
        async def generate_triage(
            self,
            ticket_text: str,
            retrieved_chunks: list[RetrievedChunk],
        ) -> LLMDecision:
            if "FAIL" in ticket_text:
                raise LLMUpstreamError("Upstream timeout on single item")
            return LLMDecision(
                severity="critical",
                category="infrastructure",
                root_cause_hypothesis="Container exceeded memory limit",
                recommended_actions=["Run kubectl describe pod"],
                cited_chunk_ids=[c.chunk.chunk_id for c in retrieved_chunks[:1]],
                confidence=0.88,
            )

    test_app.dependency_overrides[get_llm_provider] = lambda: PartialFailureProvider()
    try:
        response = await async_client.post(
            "/api/v1/triage/batch",
            json={
                "tickets": [
                    {"ticket_id": "INC-1", "ticket_text": "Kubernetes pod OOMKilled Exit Code 137"},
                    {"ticket_id": "INC-2", "ticket_text": "FAIL this ticket"},
                ]
            },
        )
    finally:
        test_app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["succeeded"] == 1
    assert body["failed"] == 1
    assert body["results"][0]["status"] == "success"
    assert body["results"][1]["status"] == "error"


async def test_single_triage_maps_upstream_error_to_502(
    test_app: FastAPI,
    async_client: AsyncClient,
) -> None:
    class BrokenProvider:
        async def generate_triage(
            self,
            ticket_text: str,
            retrieved_chunks: list[RetrievedChunk],
        ) -> LLMDecision:
            raise LLMUpstreamError("Provider returned 503")

    test_app.dependency_overrides[get_llm_provider] = lambda: BrokenProvider()
    try:
        response = await async_client.post(
            "/api/v1/triage",
            json={"ticket_text": "PostgreSQL connection pool exhausted"},
        )
    finally:
        test_app.dependency_overrides.clear()

    assert response.status_code == 502
    body = response.json()
    assert body["error"]["code"] == "llm_upstream_error"
    assert "Provider returned 503" in body["error"]["message"]
