from typing import Literal

from pydantic import BaseModel, Field, field_validator

Severity = Literal["low", "medium", "high", "critical"]


class Citation(BaseModel):
    """Reference to a retrieved knowledge chunk supporting the triage report."""

    document_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    relevance_score: float = Field(ge=0.0, le=1.0)


class TriageRequest(BaseModel):
    """Single incident or support ticket submitted for triage."""

    ticket_text: str = Field(min_length=1, max_length=10_000)
    ticket_id: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("ticket_text")
    @classmethod
    def ticket_text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ticket_text must not be empty or whitespace only.")
        return cleaned


class LLMDecision(BaseModel):
    """Strict structured output contract expected from the LLM provider."""

    severity: Severity
    category: str = Field(min_length=1, max_length=100)
    root_cause_hypothesis: str = Field(min_length=1)
    recommended_actions: list[str] = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("category", "root_cause_hypothesis")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned

    @field_validator("recommended_actions")
    @classmethod
    def actions_must_be_non_empty(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item.strip()]
        if not cleaned:
            raise ValueError("recommended_actions must contain at least one non-empty item.")
        return cleaned


class TriageReport(BaseModel):
    """Validated triage response returned by the API."""

    request_id: str = Field(min_length=1)
    severity: Severity
    category: str = Field(min_length=1)
    root_cause_hypothesis: str = Field(min_length=1)
    recommended_actions: list[str] = Field(min_length=1)
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool
    latency_ms: int = Field(ge=0)


class BatchTriageRequest(BaseModel):
    """Batch request containing up to 20 tickets for concurrent processing."""

    tickets: list[TriageRequest] = Field(min_length=1, max_length=20)


class BatchTriageItemResult(BaseModel):
    """Per-item outcome within a batch triage response."""

    index: int = Field(ge=0)
    ticket_id: str | None = None
    status: Literal["success", "error"]
    report: TriageReport | None = None
    error: str | None = None


class BatchTriageResponse(BaseModel):
    """Aggregated response for a batch triage job with per-item error isolation."""

    request_id: str = Field(min_length=1)
    total: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    results: list[BatchTriageItemResult]
