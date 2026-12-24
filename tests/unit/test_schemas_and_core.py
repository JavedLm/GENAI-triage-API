from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from genai_triage_api.core.config import Settings
from genai_triage_api.core.exceptions import DocumentNotFoundError, register_exception_handlers
from genai_triage_api.core.logging import request_id_middleware
from genai_triage_api.main import create_app
from genai_triage_api.schemas.documents import IngestRequest
from genai_triage_api.schemas.triage import BatchTriageRequest, TriageReport, TriageRequest


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = Settings()
    assert settings.llm_provider == "mock"


def test_ingest_request_strips_and_rejects_blank() -> None:
    req = IngestRequest(document_id="  runbook_auth.md  ", content="  # Auth Runbook  ")
    assert req.document_id == "runbook_auth.md"
    assert req.content == "# Auth Runbook"

    with pytest.raises(ValidationError):
        IngestRequest(document_id="   ", content="valid content")

    with pytest.raises(ValidationError):
        IngestRequest(document_id="doc.md", content="   ")


def test_triage_report_enforces_bounds() -> None:
    valid = TriageReport(
        request_id="req_123",
        severity="high",
        category="authentication",
        root_cause_hypothesis="JWT key mismatch",
        recommended_actions=["Check JWKS cache"],
        citations=[],
        confidence=0.85,
        needs_human_review=False,
        latency_ms=120,
    )
    assert valid.severity == "high"

    with pytest.raises(ValidationError):
        TriageReport.model_validate(
            {
                "request_id": "req_123",
                "severity": "urgent",
                "category": "auth",
                "root_cause_hypothesis": "Cause",
                "recommended_actions": ["Step 1"],
                "citations": [],
                "confidence": 0.85,
                "needs_human_review": False,
                "latency_ms": 10,
            }
        )

    with pytest.raises(ValidationError):
        TriageReport(
            request_id="req_123",
            severity="low",
            category="auth",
            root_cause_hypothesis="Cause",
            recommended_actions=["Step 1"],
            citations=[],
            confidence=1.5,
            needs_human_review=False,
            latency_ms=10,
        )


def test_batch_triage_request_limits() -> None:
    with pytest.raises(ValidationError):
        BatchTriageRequest(tickets=[])

    too_many = [TriageRequest(ticket_text=f"Ticket {i}") for i in range(21)]
    with pytest.raises(ValidationError):
        BatchTriageRequest(tickets=too_many)


async def test_request_id_header_attached_and_preserved() -> None:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_auto = await client.get("/api/v1/health")
        assert res_auto.status_code == 200
        assert res_auto.headers["X-Request-ID"].startswith("req_")

        res_custom = await client.get("/api/v1/health", headers={"X-Request-ID": "custom-123"})
        assert res_custom.headers["X-Request-ID"] == "custom-123"


async def test_domain_exception_handler_returns_json() -> None:
    app = FastAPI()
    app.middleware("http")(request_id_middleware)
    register_exception_handlers(app)

    @app.get("/missing")
    async def missing() -> dict[str, str]:
        raise DocumentNotFoundError("Document 'foo.md' was not found.")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/missing", headers={"X-Request-ID": "req_test_404"})

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "document_not_found"
    assert body["error"]["request_id"] == "req_test_404"
