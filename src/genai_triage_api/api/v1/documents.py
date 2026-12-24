from fastapi import APIRouter, status

from genai_triage_api.api.deps import ChunkerDep, DocumentStoreDep
from genai_triage_api.schemas.documents import (
    DocumentListResponse,
    IngestRequest,
    IngestResponse,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Chunk and index a knowledge document",
)
async def ingest_document(
    payload: IngestRequest,
    chunker: ChunkerDep,
    document_store: DocumentStoreDep,
) -> IngestResponse:
    """Split a Markdown or text document into chunks and add it to the search store."""
    chunks = chunker.chunk_document(
        document_id=payload.document_id,
        content=payload.content,
        metadata=payload.metadata,
    )
    created = document_store.add_chunks(payload.document_id, chunks)
    return IngestResponse(
        document_id=payload.document_id,
        chunks_created=created,
        total_chunks_indexed=document_store.total_chunks(),
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List indexed knowledge documents",
)
async def list_documents(document_store: DocumentStoreDep) -> DocumentListResponse:
    """Return all indexed document IDs along with per-document and total chunk counts."""
    documents = document_store.list_documents()
    return DocumentListResponse(
        documents=documents,
        total_documents=len(documents),
        total_chunks=document_store.total_chunks(),
    )
