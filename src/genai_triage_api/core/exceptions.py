from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from genai_triage_api.core.logging import get_request_id


class TriageAPIError(Exception):
    """Base domain exception for API errors with structured HTTP responses."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class DocumentNotFoundError(TriageAPIError):
    """Raised when a requested knowledge document does not exist."""

    status_code = 404
    error_code = "document_not_found"


class LLMUpstreamError(TriageAPIError):
    """Raised when the upstream LLM provider fails or returns invalid output."""

    status_code = 502
    error_code = "llm_upstream_error"


class RateLimitExceededError(TriageAPIError):
    """Raised when upstream or internal rate limits are exceeded."""

    status_code = 429
    error_code = "rate_limit_exceeded"


async def triage_api_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Convert domain exceptions into consistent JSON error payloads."""
    if not isinstance(exc, TriageAPIError):
        raise exc

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.error_code,
                "message": exc.message,
                "request_id": get_request_id(),
                "path": request.url.path,
            }
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach domain exception handlers to the FastAPI application."""
    app.add_exception_handler(TriageAPIError, triage_api_error_handler)
