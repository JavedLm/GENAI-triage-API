from pydantic import BaseModel, Field, field_validator


class IngestRequest(BaseModel):
    """Payload for ingesting a Markdown or plain-text knowledge document."""

    document_id: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("document_id", "content")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class DocumentChunk(BaseModel):
    """A single indexed chunk derived from a knowledge document."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    metadata: dict[str, str] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    """Confirmation returned after chunking and indexing a document."""

    document_id: str
    chunks_created: int = Field(ge=0)
    total_chunks_indexed: int = Field(ge=0)


class DocumentSummary(BaseModel):
    """Metadata summary for a single indexed document."""

    document_id: str
    chunk_count: int = Field(ge=0)


class DocumentListResponse(BaseModel):
    """Response listing all indexed knowledge documents."""

    documents: list[DocumentSummary]
    total_documents: int = Field(ge=0)
    total_chunks: int = Field(ge=0)


class RetrievedChunk(BaseModel):
    """A retrieved document chunk paired with its similarity score."""

    chunk: DocumentChunk
    score: float = Field(ge=0.0, le=1.0)
