import asyncio
import statistics
import time
from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError

from genai_triage_api.api.deps import build_llm_provider
from genai_triage_api.core.config import Settings
from genai_triage_api.repositories.vector_store import InMemoryTFIDFStore
from genai_triage_api.schemas.triage import Severity, TriageReport, TriageRequest
from genai_triage_api.services.chunker import MarkdownChunker, load_markdown_directory
from genai_triage_api.services.triage_service import TriageService


class EvalCase(BaseModel):
    """Single labeled evaluation case."""

    id: str
    ticket_text: str
    expected_doc_id: str
    expected_severity: Severity


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def _load_eval_cases(cases_path: Path) -> list[EvalCase]:
    return TypeAdapter(list[EvalCase]).validate_json(cases_path.read_text(encoding="utf-8"))


async def run_evaluation(
    cases_path: Path = Path("data/eval_cases.json"),
    kb_dir: Path = Path("data/knowledge_base"),
    top_k: int = 3,
) -> None:
    """Run retrieval and triage accuracy benchmarks and print a summary table."""
    settings = Settings()
    chunker = MarkdownChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    store = InMemoryTFIDFStore()

    for doc_id, chunks in load_markdown_directory(kb_dir, chunker):
        store.add_chunks(doc_id, chunks)

    provider = build_llm_provider(settings)
    service = TriageService(
        document_store=store,
        llm_provider=provider,
        settings=settings,
    )

    cases = await asyncio.to_thread(_load_eval_cases, cases_path)
    total = len(cases)
    retrieval_hits = 0
    schema_passes = 0
    severity_hits = 0
    latencies_ms: list[float] = []

    for case in cases:
        retrieved = store.search(case.ticket_text, top_k=top_k)
        retrieved_docs = {item.chunk.document_id for item in retrieved}
        if case.expected_doc_id in retrieved_docs:
            retrieval_hits += 1

        start = time.perf_counter()
        try:
            report = await service.triage_ticket(
                TriageRequest(ticket_id=case.id, ticket_text=case.ticket_text, top_k=top_k),
                request_id=f"eval_{case.id}",
            )
            TriageReport.model_validate(report.model_dump())
            schema_passes += 1
            if report.severity == case.expected_severity:
                severity_hits += 1
        except ValidationError:
            pass
        finally:
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    retrieval_rate = (retrieval_hits / total) * 100.0 if total else 0.0
    schema_rate = (schema_passes / total) * 100.0 if total else 0.0
    severity_rate = (severity_hits / total) * 100.0 if total else 0.0
    median_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_ms = _percentile(latencies_ms, 95.0)

    print(f"\nGenAI Triage API Evaluation ({total} cases | provider={settings.llm_provider})")
    print("-" * 62)
    print(f"{'Metric':<36} | {'Result':>21}")
    print("-" * 62)
    print(f"{f'Top-{top_k} Retrieval Hit Rate':<36} | {retrieval_rate:>19.1f}%")
    print(f"{'Schema Validation Pass Rate':<36} | {schema_rate:>19.1f}%")
    print(f"{'Severity Classification Accuracy':<36} | {severity_rate:>19.1f}%")
    print(f"{'Median Latency':<36} | {median_ms:>18.2f} ms")
    print(f"{'p95 Latency':<36} | {p95_ms:>18.2f} ms")
    print("-" * 62)


if __name__ == "__main__":
    asyncio.run(run_evaluation())
