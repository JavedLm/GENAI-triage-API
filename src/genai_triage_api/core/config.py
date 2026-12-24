from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "GenAI Triage API"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    llm_provider: Literal["mock", "openai"] = "mock"
    openai_api_key: str = ""
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"

    max_concurrency: int = Field(default=5, ge=1, le=50)
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    similarity_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    knowledge_base_dir: str = "data/knowledge_base"
    auto_seed_knowledge_base: bool = True
    chunk_size: int = Field(default=500, ge=50, le=5000)
    chunk_overlap: int = Field(default=80, ge=0, le=1000)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
