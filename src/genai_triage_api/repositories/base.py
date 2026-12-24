from typing import Protocol

from genai_triage_api.schemas.documents import (
    DocumentChunk,
    DocumentSummary,
    RetrievedChunk,
)


class DocumentStore(Protocol):
    """Protocol interface for storing and retrieving knowledge chunks."""

    def add_chunks(self, document_id: str, chunks: list[DocumentChunk]) -> int:
        """Store or replace all chunks for a document and return the stored chunk count."""
        ...

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return the top-k most relevant chunks ranked by descending similarity."""
        ...

    def list_documents(self) -> list[DocumentSummary]:
        """Return summaries of all indexed documents."""
        ...

    def total_chunks(self) -> int:
        """Return total number of indexed chunks across all documents."""
        ...
