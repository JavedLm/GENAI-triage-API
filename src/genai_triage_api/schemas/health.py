from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness and readiness status of the triage service."""

    status: Literal["ok"] = "ok"
    version: str
    provider_mode: Literal["mock", "openai"]
    loaded_documents: int = Field(ge=0)
    loaded_chunks: int = Field(ge=0)
