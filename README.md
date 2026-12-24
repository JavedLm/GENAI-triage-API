# genai-triage-api

![CI](https://github.com/JavedLm/GENAI-triage-API/actions/workflows/ci.yml/badge.svg)

An asynchronous, production-structured **GenAI Knowledge & Incident Triage API** built with modern Python (`uv`, `FastAPI`, `Pydantic v2`, `asyncio`, `scikit-learn`, `openai`, `ruff`, and `ty`).

The service ingests internal Markdown/text engineering runbooks, accepts single or batched support/incident tickets, retrieves the most relevant historical context, and returns a strictly validated JSON triage report containing severity, root-cause hypothesis, grounded source citations, recommended remediation steps, and a deterministic `needs_human_review` flag.

---

## Architecture

```mermaid
flowchart LR
    Client[Client / Ticketing System] --> API[FastAPI Layer<br/>api/v1 + Request ID Middleware]
    API --> Service[TriageService<br/>asyncio.Semaphore + Guardrails]
    Service --> Store[(DocumentStore Protocol<br/>InMemoryTFIDFStore)]
    Service --> LLM[LLMProvider Protocol<br/>OpenAIProvider / MockLLMProvider]
    KB[Markdown Runbooks<br/>data/knowledge_base] --> Chunker[MarkdownChunker] --> Store
    Service --> Report[Validated TriageReport JSON]
```

### Layered Package Layout
* `src/genai_triage_api/api/` — HTTP routes (`/api/v1/*`) and FastAPI `Depends` dependency wiring.
* `src/genai_triage_api/services/` — Deterministic chunking, `LLMProvider` implementations, and async RAG/batch orchestration.
* `src/genai_triage_api/repositories/` — `DocumentStore` `Protocol` and local `scikit-learn` TF-IDF cosine retriever.
* `src/genai_triage_api/schemas/` — Strict Pydantic v2 request/response data contracts.
* `src/genai_triage_api/core/` — `pydantic-settings` configuration, structured JSON logging, and domain exception handlers.

---

## Quickstart

### Local (with `uv`)
```bash
uv sync
uv run uvicorn genai_triage_api.main:app --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

By default, `LLM_PROVIDER=mock` is active so the API runs completely offline at zero cost. To switch to OpenAI (or any OpenAI-compatible endpoint such as OpenRouter, Groq, or Ollama), copy `.env.example` to `.env` and set `LLM_PROVIDER=openai` along with `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`).

### Docker Compose
```bash
docker compose up --build
```

---

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/health` | `GET` | Liveness/readiness check with provider mode and loaded chunk counts |
| `/api/v1/documents/ingest` | `POST` | Chunk, index, and store a Markdown/text knowledge document |
| `/api/v1/documents` | `GET` | List indexed document IDs and chunk counts |
| `/api/v1/triage` | `POST` | Retrieve top-k context chunks and generate a validated triage report |
| `/api/v1/triage/batch` | `POST` | Process up to 20 tickets concurrently with `asyncio.Semaphore` and per-item error isolation |

### Example Request & Response

```bash
curl -X POST [http://127.0.0.1:8000/api/v1/triage](http://127.0.0.1:8000/api/v1/triage) \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "INC-401",
    "ticket_text": "Users are seeing HTTP 401 Unauthorized errors after JWT key rotation.",
    "top_k": 3
  }'
```

```json
{
  "request_id": "req_9f2a1c3d4e5f",
  "severity": "high",
  "category": "authentication",
  "root_cause_hypothesis": "The API gateway caches the JSON Web Key Set (JWKS) public keys. When the auth service rotates its signing key ID (`kid`), requests signed with the new key fail validation until the gateway refreshes its cache.",
  "recommended_actions": [
    "Verify the active signing key ID (`kid`) in the auth service environment configuration.",
    "Check the JWKS cache TTL on the API gateway and trigger a manual JWKS cache flush if stale.",
    "Confirm both old and new public keys remain published in the `/.well-known/jwks.json` endpoint during the 24-hour rotation overlap window."
  ],
  "citations": [
    {
      "document_id": "runbook_auth_jwt.md",
      "chunk_id": "runbook_auth_jwt.md#0",
      "relevance_score": 0.4821
    }
  ],
  "confidence": 0.89,
  "needs_human_review": false,
  "latency_ms": 2
}
```

---

## Quality Checks & Evaluation

Run linting, formatting, static type checking, and the full test suite:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

Run the retrieval and triage benchmark across the 16 labeled incident cases in `data/eval_cases.json`:

```bash
uv run python eval/run_eval.py
```

### Evaluation Benchmarks (16 Labeled Incident Cases)

| Metric | `MockLLMProvider` (Offline) | Groq `openai/gpt-oss-20b` (v1: `json_object`) | Groq `openai/gpt-oss-20b` (v2: strict `json_schema` + rubric) |
|---|---|---|---|
| Top-3 Retrieval Hit Rate | `100.0%` | `100.0%` | `100.0%` |
| Schema Validation Pass Rate | `100.0%` | `87.5%` | `100.0%` |
| Severity Classification Accuracy | `100.0%` | `37.5%` | `75.0%` |
| Median Latency | `0.80 ms` | `749.97 ms` | `720.87 ms` |
| p95 Latency | `0.94 ms` | `980.44 ms` | `970.27 ms` |

**Key Takeaway:** Switching `OpenAIProvider` from generic `json_object` mode to strict `json_schema` constrained decoding eliminated dropped required fields (`87.5% -> 100.0%`), and adding an explicit severity rubric doubled live classification accuracy (`37.5% -> 75.0%`).
---

## Engineering Decisions

* **Protocol-Based Dependency Injection:** Defining `DocumentStore` and `LLMProvider` as Python `Protocol` interfaces decouples business logic from infrastructure. Swapping from local TF-IDF to a hosted vector DB—or from `MockLLMProvider` to OpenAI/Ollama—requires zero changes to `TriageService`.
* **Bounded `asyncio.Semaphore` Batching:** Batch requests execute concurrently via `asyncio.gather(..., return_exceptions=True)` behind a configurable `MAX_CONCURRENCY` semaphore. This maximizes throughput without tripping upstream rate limits while isolating failures so one bad item never fails the whole batch.
* **Cost-Free Deterministic Testing:** All 30 unit and integration tests run offline against `MockLLMProvider` and `app.dependency_overrides`, keeping GitHub Actions CI fast, free, and 100% reproducible.
* **Python-Side Human-in-the-Loop Guardrails:** LLMs are never trusted to police themselves. `TriageService` strips any hallucinated chunk IDs not present in retrieved context and forces `needs_human_review = True` whenever confidence drops below `CONFIDENCE_THRESHOLD` or retrieval similarity fails to clear `SIMILARITY_THRESHOLD`.