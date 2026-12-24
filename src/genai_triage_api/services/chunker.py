from pathlib import Path

from genai_triage_api.schemas.documents import DocumentChunk


class MarkdownChunker:
    """Deterministically splits Markdown or plain text into overlapping chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        document_id: str,
        content: str,
        metadata: dict[str, str] | None = None,
    ) -> list[DocumentChunk]:
        """Split a document into ordered DocumentChunk instances with deterministic IDs."""
        cleaned = content.strip()
        if not cleaned:
            return []

        blocks = self._split_into_blocks(cleaned)
        raw_chunks = self._pack_blocks(blocks)
        base_metadata = dict(metadata) if metadata else {}

        return [
            DocumentChunk(
                chunk_id=f"{document_id}#{index}",
                document_id=document_id,
                content=text,
                chunk_index=index,
                metadata=dict(base_metadata),
            )
            for index, text in enumerate(raw_chunks)
        ]

    def _split_into_blocks(self, text: str) -> list[str]:
        """Group lines into heading-aware paragraph blocks."""
        blocks: list[str] = []
        current_lines: list[str] = []

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                if current_lines and not all(ln.startswith("#") for ln in current_lines):
                    blocks.append("\n".join(current_lines))
                    current_lines = []
                continue

            if stripped.startswith("#") and current_lines:
                blocks.append("\n".join(current_lines))
                current_lines = [stripped]
            else:
                current_lines.append(stripped)

        if current_lines:
            blocks.append("\n".join(current_lines))

        return blocks

    def _pack_blocks(self, blocks: list[str]) -> list[str]:
        """Combine blocks into bounded chunks while preserving overlap."""
        chunks: list[str] = []
        current = ""

        for block in blocks:
            if len(block) > self.chunk_size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(self._slice_long_text(block))
                continue

            if not current:
                current = block
                continue

            candidate = f"{current}\n\n{block}"
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                chunks.append(current)
                overlap = current[-self.chunk_overlap :].strip() if self.chunk_overlap > 0 else ""
                with_overlap = f"{overlap}\n\n{block}" if overlap else block
                current = with_overlap if len(with_overlap) <= self.chunk_size else block

        if current:
            chunks.append(current)

        return chunks

    def _slice_long_text(self, text: str) -> list[str]:
        """Split a single oversized block using a deterministic sliding window."""
        pieces: list[str] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= len(text):
                break
            start += step

        return pieces


def load_markdown_directory(
    directory: Path,
    chunker: MarkdownChunker,
) -> list[tuple[str, list[DocumentChunk]]]:
    """Read and chunk all Markdown files in a directory in deterministic filename order."""
    if not directory.exists():
        return []

    results: list[tuple[str, list[DocumentChunk]]] = []
    for path in sorted(directory.glob("*.md")):
        content = path.read_text(encoding="utf-8-sig")
        chunks = chunker.chunk_document(
            document_id=path.name,
            content=content,
            metadata={"source": str(path.name)},
        )
        results.append((path.name, chunks))
    return results
