from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from genai_triage_api.schemas.documents import (
    DocumentChunk,
    DocumentSummary,
    RetrievedChunk,
)


class InMemoryTFIDFStore:
    """Local TF-IDF + cosine similarity implementation of DocumentStore."""

    def __init__(self) -> None:
        self._chunks_by_doc: dict[str, list[DocumentChunk]] = {}
        self._chunks: list[DocumentChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None

    def add_chunks(self, document_id: str, chunks: list[DocumentChunk]) -> int:
        """Store or replace chunks for a document and rebuild the TF-IDF index."""
        if chunks:
            self._chunks_by_doc[document_id] = list(chunks)
        else:
            self._chunks_by_doc.pop(document_id, None)

        self._rebuild_index()
        return len(chunks)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Rank stored chunks against the query and return up to top_k positive matches."""
        cleaned_query = query.strip()
        if top_k <= 0 or not cleaned_query or self._vectorizer is None or self._matrix is None:
            return []

        query_vector = self._vectorizer.transform([cleaned_query])
        raw_scores = cosine_similarity(query_vector, self._matrix).flatten()

        ranked: list[RetrievedChunk] = []
        for chunk, raw_score in zip(self._chunks, raw_scores, strict=True):
            clamped = min(1.0, max(0.0, float(raw_score)))
            if clamped > 0.0:
                ranked.append(RetrievedChunk(chunk=chunk, score=round(clamped, 4)))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    def list_documents(self) -> list[DocumentSummary]:
        """Return sorted summaries for all indexed documents."""
        return [
            DocumentSummary(document_id=doc_id, chunk_count=len(chunks))
            for doc_id, chunks in sorted(self._chunks_by_doc.items())
        ]

    def total_chunks(self) -> int:
        """Return total count of indexed chunks."""
        return len(self._chunks)

    def _rebuild_index(self) -> None:
        """Rebuild the flattened chunk list and TF-IDF matrix."""
        self._chunks = [
            chunk for doc_id in sorted(self._chunks_by_doc) for chunk in self._chunks_by_doc[doc_id]
        ]

        if not self._chunks:
            self._vectorizer = None
            self._matrix = None
            return

        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        try:
            matrix = vectorizer.fit_transform([chunk.content for chunk in self._chunks])
        except ValueError:
            self._vectorizer = None
            self._matrix = None
            return

        self._vectorizer = vectorizer
        self._matrix = matrix
