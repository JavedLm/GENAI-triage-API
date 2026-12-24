from pathlib import Path

import pytest

from genai_triage_api.repositories.vector_store import InMemoryTFIDFStore
from genai_triage_api.services.chunker import MarkdownChunker, load_markdown_directory


def test_empty_store_returns_no_results() -> None:
    store = InMemoryTFIDFStore()
    assert store.total_chunks() == 0
    assert store.list_documents() == []
    assert store.search("database timeout") == []


def test_reingesting_same_document_replaces_old_chunks() -> None:
    chunker = MarkdownChunker(chunk_size=300, chunk_overlap=40)
    store = InMemoryTFIDFStore()

    initial = chunker.chunk_document("doc.md", "Original Redis cache eviction runbook.")
    store.add_chunks("doc.md", initial)
    assert store.total_chunks() == 1

    updated = chunker.chunk_document(
        "doc.md", "Updated Kubernetes OOMKilled troubleshooting guide."
    )
    store.add_chunks("doc.md", updated)

    assert store.total_chunks() == 1
    assert len(store.list_documents()) == 1
    results = store.search("Kubernetes OOMKilled")
    assert len(results) == 1
    assert "Kubernetes" in results[0].chunk.content


@pytest.mark.parametrize(
    ("query", "expected_doc"),
    [
        ("Users get 401 Unauthorized after JWT key rotation", "runbook_auth_jwt.md"),
        ("PostgreSQL QueuePool connection timeout expired", "runbook_db_connection_pool.md"),
        ("HTTP 429 Too Many Requests with Retry-After header", "runbook_api_rate_limits.md"),
        (
            "Kubernetes pods stuck in CrashLoopBackOff OOMKilled Exit Code 137",
            "runbook_k8s_oomkill.md",
        ),
        (
            "Stripe payment webhooks timing out and invoices stay unpaid",
            "runbook_billing_webhooks.md",
        ),
    ],
)
def test_knowledge_base_top3_retrieval_accuracy(query: str, expected_doc: str) -> None:
    kb_dir = Path("data/knowledge_base")
    chunker = MarkdownChunker(chunk_size=500, chunk_overlap=80)
    store = InMemoryTFIDFStore()

    loaded = load_markdown_directory(kb_dir, chunker)
    assert len(loaded) >= 12

    for doc_id, chunks in loaded:
        store.add_chunks(doc_id, chunks)

    results = store.search(query, top_k=3)
    top_doc_ids = [item.chunk.document_id for item in results]

    assert results
    assert expected_doc in top_doc_ids
    assert results[0].score >= results[-1].score
