import pytest

from genai_triage_api.services.chunker import MarkdownChunker


def test_chunker_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size=100, chunk_overlap=-1)

    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size=100, chunk_overlap=100)


def test_chunker_returns_empty_for_blank_content() -> None:
    chunker = MarkdownChunker(chunk_size=200, chunk_overlap=40)
    assert chunker.chunk_document("empty.md", "   \n\n  ") == []


def test_chunker_produces_deterministic_ids_and_preserves_metadata() -> None:
    content = (
        "# Auth Runbook\n\n"
        "Users see 401 errors after JWT signing key rotation.\n\n"
        "## Steps\n\n"
        "Flush the JWKS cache on the API gateway and verify the active kid."
    )
    chunker = MarkdownChunker(chunk_size=120, chunk_overlap=25)

    first_run = chunker.chunk_document("runbook_auth.md", content, metadata={"team": "platform"})
    second_run = chunker.chunk_document("runbook_auth.md", content, metadata={"team": "platform"})

    assert len(first_run) >= 2
    assert [c.chunk_id for c in first_run] == [
        f"runbook_auth.md#{i}" for i in range(len(first_run))
    ]
    assert [c.content for c in first_run] == [c.content for c in second_run]
    assert all(c.metadata == {"team": "platform"} for c in first_run)


def test_chunker_splits_single_oversized_paragraph_with_overlap() -> None:
    long_paragraph = "word " * 100
    chunker = MarkdownChunker(chunk_size=100, chunk_overlap=20)

    chunks = chunker.chunk_document("long.md", long_paragraph)

    assert len(chunks) > 1
    assert all(len(c.content) <= 100 for c in chunks)
