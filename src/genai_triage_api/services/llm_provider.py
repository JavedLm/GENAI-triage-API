import asyncio
import logging
import re
from typing import Any, Protocol

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from genai_triage_api.core.exceptions import LLMUpstreamError, RateLimitExceededError
from genai_triage_api.schemas.documents import RetrievedChunk
from genai_triage_api.schemas.triage import LLMDecision, Severity

logger = logging.getLogger(__name__)


class LLMProvider(Protocol):
    """Protocol interface for any LLM backend that produces a triage decision."""

    async def generate_triage(
        self,
        ticket_text: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> LLMDecision:
        """Analyze a ticket with retrieved context and return a validated LLMDecision."""
        ...


_DOC_RULES: dict[str, tuple[Severity, str]] = {
    "runbook_auth_jwt.md": ("high", "authentication"),
    "runbook_db_connection_pool.md": ("critical", "database"),
    "runbook_db_slow_queries.md": ("medium", "database"),
    "runbook_api_rate_limits.md": ("medium", "api-gateway"),
    "runbook_deployment_rollback.md": ("high", "deployment"),
    "runbook_billing_webhooks.md": ("high", "billing"),
    "runbook_redis_cache_eviction.md": ("high", "caching"),
    "runbook_k8s_oomkill.md": ("critical", "infrastructure"),
    "runbook_tls_cert_expiry.md": ("critical", "security"),
    "runbook_email_delivery.md": ("medium", "messaging"),
    "runbook_search_index_lag.md": ("low", "search"),
    "runbook_s3_upload_failures.md": ("medium", "storage"),
}


class MockLLMProvider:
    """Deterministic offline LLMProvider for local dev and cost-free CI tests."""

    async def generate_triage(
        self,
        ticket_text: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> LLMDecision:
        if not retrieved_chunks or retrieved_chunks[0].score < 0.15:
            return LLMDecision(
                severity=self._infer_fallback_severity(ticket_text),
                category="general",
                root_cause_hypothesis=(
                    "Insufficient matching runbook context to determine a specific root cause."
                ),
                recommended_actions=[
                    "Collect full error logs, timestamps, and affected service versions.",
                    "Escalate to the on-call engineer for manual investigation.",
                ],
                cited_chunk_ids=[],
                confidence=0.42,
            )

        top = retrieved_chunks[0]
        doc_id = top.chunk.document_id
        severity, category = _DOC_RULES.get(
            doc_id,
            (self._infer_fallback_severity(ticket_text), "operations"),
        )

        cited_ids = [item.chunk.chunk_id for item in retrieved_chunks if item.score >= 0.15][:2]
        hypothesis = self._extract_section(
            top.chunk.content,
            "Root Cause",
            fallback=f"Incident matches known pattern documented in {doc_id}.",
        )
        actions = self._extract_steps(top.chunk.content)
        if not actions:
            actions = [
                f"Follow the remediation steps documented in {doc_id}.",
                "Verify service health metrics after applying the fix.",
            ]

        confidence = min(0.95, round(0.65 + (top.score * 0.5), 2))
        return LLMDecision(
            severity=severity,
            category=category,
            root_cause_hypothesis=hypothesis,
            recommended_actions=actions,
            cited_chunk_ids=cited_ids,
            confidence=confidence,
        )

    def _infer_fallback_severity(self, ticket_text: str) -> Severity:
        lowered = ticket_text.lower()
        if any(word in lowered for word in ("outage", "down", "critical", "oomkilled", "expired")):
            return "critical"
        if any(word in lowered for word in ("401", "500", "503", "rollback", "payment")):
            return "high"
        if any(word in lowered for word in ("slow", "429", "delay", "latency", "cors")):
            return "medium"
        return "low"

    def _extract_section(self, text: str, heading: str, fallback: str) -> str:
        pattern = rf"##\s+{re.escape(heading)}\s*\n+(.*?)(?:\n+##\s+|\Z)"
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            return fallback
        cleaned = " ".join(line.strip() for line in match.group(1).splitlines() if line.strip())
        return cleaned or fallback

    def _extract_steps(self, text: str) -> list[str]:
        steps: list[str] = []
        for line in text.splitlines():
            match = re.match(r"^\s*\d+\.\s+(.*)$", line)
            if match and match.group(1).strip():
                steps.append(match.group(1).strip())
        return steps


_LLM_DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "severity": {
            "type": "string",
            "enum": ["critical", "high", "medium", "low"],
        },
        "category": {"type": "string"},
        "root_cause_hypothesis": {"type": "string"},
        "recommended_actions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "cited_chunk_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "confidence": {"type": "number"},
    },
    "required": [
        "severity",
        "category",
        "root_cause_hypothesis",
        "recommended_actions",
        "cited_chunk_ids",
        "confidence",
    ],
    "additionalProperties": False,
}


class OpenAIProvider:
    """Async OpenAI-compatible LLMProvider with retries, timeouts, and strict validation."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        client: Any = None,
    ) -> None:
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._client: Any = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url or None,
            max_retries=0,
        )

    async def generate_triage(
        self,
        ticket_text: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> LLMDecision:
        messages = self._build_messages(ticket_text, retrieved_chunks)

        for attempt in range(self._max_retries + 1):
            try:
                response = await asyncio.wait_for(
                    self._client.chat.completions.create(
                        model=self._model,
                        temperature=0.0,
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": "llm_decision",
                                "strict": True,
                                "schema": _LLM_DECISION_JSON_SCHEMA,
                            },
                        },
                        messages=messages,
                    ),
                    timeout=self._timeout_seconds,
                )
                return self._parse_response(response)
            except RateLimitError as exc:
                if attempt < self._max_retries:
                    await self._backoff(attempt, exc)
                    continue
                raise RateLimitExceededError("Upstream LLM rate limit exceeded.") from exc
            except (TimeoutError, APITimeoutError, APIConnectionError) as exc:
                if attempt < self._max_retries:
                    await self._backoff(attempt, exc)
                    continue
                raise LLMUpstreamError(f"Upstream LLM request timed out or failed: {exc}") from exc
            except APIStatusError as exc:
                if exc.status_code >= 500 and attempt < self._max_retries:
                    await self._backoff(attempt, exc)
                    continue
                raise LLMUpstreamError(
                    f"Upstream LLM returned HTTP {exc.status_code}: {exc.message}"
                ) from exc
            except LLMUpstreamError:
                raise
            except Exception as exc:
                raise LLMUpstreamError(f"Unexpected LLM provider error: {exc}") from exc

        raise LLMUpstreamError("Upstream LLM request failed after exhausting retries.")

    async def _backoff(self, attempt: int, exc: Exception) -> None:
        delay = self._retry_base_delay * (2**attempt)
        logger.warning(
            "Transient LLM error on attempt %s (%s); retrying in %.2fs",
            attempt + 1,
            type(exc).__name__,
            delay,
        )
        await asyncio.sleep(delay)

    def _build_messages(
        self,
        ticket_text: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> list[dict[str, str]]:
        if retrieved_chunks:
            context_blocks = [
                (
                    f"[chunk_id: {item.chunk.chunk_id} | "
                    f"document_id: {item.chunk.document_id} | "
                    f"score: {item.score:.4f}]\n{item.chunk.content}"
                )
                for item in retrieved_chunks
            ]
            context_text = "\n\n---\n\n".join(context_blocks)
        else:
            context_text = "No matching runbook chunks were retrieved."

        system_prompt = (
            "You are an incident triage assistant. Analyze the support ticket using ONLY the "
            "provided runbook context chunks. Cite only chunk_id values that appear verbatim "
            "in the context. If the context does not clearly match the ticket, return a "
            "confidence score below 0.50 and an empty cited_chunk_ids list.\n\n"
            "Classify severity using this rubric:\n"
            "- critical: Widespread outage or hard infrastructure/security failure "
            "(database connection pool exhaustion, Kubernetes OOMKilled/CrashLoopBackOff, "
            "expired TLS certificates breaking HTTPS).\n"
            "- high: Major customer-facing degradation in core flows (auth/JWT 401 failures, "
            "bad canary releases needing rollback, payment/billing webhook failures, "
            "severe cache evictions or stampedes).\n"
            "- medium: Partial degradation or scoped failures while the platform remains up "
            "(slow queries/replication lag, HTTP 429 rate limits, email delivery bounces, "
            "file upload/CORS errors).\n"
            "- low: Non-blocking background delay with minimal immediate user impact "
            "(search indexing lag or delayed data freshness).\n\n"
            "Return confidence as a number between 0.0 and 1.0."
        )
        user_prompt = f"Ticket:\n{ticket_text}\n\nRetrieved Runbook Context:\n{context_text}"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _parse_response(self, response: Any) -> LLMDecision:
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMUpstreamError("Upstream LLM returned no completion choices.")

        content = getattr(choices[0].message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMUpstreamError("Upstream LLM returned empty response content.")

        try:
            return LLMDecision.model_validate_json(content)
        except ValidationError as exc:
            raise LLMUpstreamError(f"LLM output failed schema validation: {exc}") from exc
