# Telco Ops AI Agent (`telco-ops-agent`)

![CI](https://github.com/yasynmddy44-crypto/telco-ops-agent/actions/workflows/ci.yml/badge.svg)

Production-oriented **Telco Operations AI Agent** built with **Python 3.12**, **`uv`**, **Qdrant Hybrid Search (Dense + BM25 RRF)**, **FastAPI**, **Docker**, and **Human-in-the-Loop (HITL)** policy guardrails.

## Architecture

```mermaid
flowchart TD
    U[Customer / Operator] --> API[FastAPI Service\n/agent/query & /actions/review]
    API --> AG[TelcoOpsAgent Orchestrator]
    AG --> RAG[Qdrant Hybrid RAG\nDense + BM25 + RRF]
    RAG -->|Out of Domain| REF[Strict Refusal Guardrail\nNo LLM / No Tool Call]
    RAG -->|Grounded Policy Citations| CRM[TelcoOperationsStore\nCRM & Billing Tools]
    CRM -->|Refund < $50| AUTO[Auto-Executed]
    CRM -->|Refund >= $50 / Promo / Roaming| HITL[Pending Supervisor Approval\nHITL Queue]
    AG --> LLM[Multi-Provider LLM Router\nRetry + Fallback]
```

## Core Components

1. **Multi-Provider LLM Router (`src/telco_ops/llm_router.py`)**
   - Supports OpenAI-compatible providers configured via Pydantic Settings.
   - Exponential-backoff retries (`tenacity`) with automatic failover to a secondary provider on rate limits or transient errors.

2. **Hybrid RAG Engine (`src/telco_ops/rag/`)**
   - Section-aware Markdown chunker across 16 Telco operational policies (`data/policies/`).
   - **Qdrant** hybrid retrieval fusing **Dense** semantic vectors and **BM25** sparse vectors via **Reciprocal Rank Fusion (RRF)**.
   - Strict policy citations (`[POL-...]`) and deterministic out-of-domain refusal guardrail.

3. **Operations Agent & HITL Guardrails (`src/telco_ops/agent/`)**
   - **`POL-BILL-01`**: Duplicate charge refunds `< $50` execute automatically; `>= $50` queue as `PENDING_APPROVAL` for human supervisor review.
   - **`POL-RET-01`**: Validates churn risk (`>= 0.65`) and tenure (`> 12 months`) before queueing `PROMO-RET-25` for approval.
   - **`POL-ROAM-03`**: Enforces the `$75` reversal cap on accidental border roaming charges before queueing for approval.

4. **FastAPI & Docker Deployment (`src/telco_ops/api/`)**
   - Typed REST API with Swagger UI (`/docs`), full HITL approval endpoints, and containerized deployment via `Dockerfile` and `docker-compose.yml`.

## Hybrid RAG Benchmark Results

Evaluated on the 25-case golden suite (`evals/rag_golden.json`: 10 exact error/SKU codes, 10 semantic paraphrases, 5 out-of-domain queries) via `uv run python evals/benchmark_rag.py`:

| Search Mode | Recall@1 | Recall@3 | MRR | Out-of-Domain Refusal |
| --- | ---: | ---: | ---: | ---: |
| `dense` | 50.0% | 50.0% | 0.500 | 100.0% |
| `sparse` | 95.0% | 100.0% | 0.975 | 100.0% |
| `hybrid` (RRF) | **100.0%** | **100.0%** | **1.000** | **100.0%** |

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health check and indexed policy count |
| `POST` | `/agent/query` | Send a customer/operator request to the AI Agent |
| `GET` | `/customers/{customer_id}` | Inspect customer account state and credit balance |
| `GET` | `/actions/pending` | List all HITL actions awaiting supervisor review |
| `POST` | `/actions/{action_id}/review` | Approve or reject a pending HITL action |

## Quickstart

### Local (`uv`)

```bash
uv sync --all-groups
uv run uvicorn telco_ops.api.app:app --reload
```

Open interactive API docs at `http://127.0.0.1:8000/docs`.

### Docker Compose

```bash
docker compose up --build
```

### Quality Checks, Tests & Benchmark

```bash
uv run python evals/benchmark_rag.py
uv run ruff check .
uv run mypy src tests
uv run pytest -v
```

## Release History

- `v0.1.0` — Project scaffold (`uv`), multi-provider LLM router with retry/fallback, and GitHub Actions CI.
- `v0.2.0` — Qdrant Hybrid RAG (Dense + BM25 RRF), refusal guardrail, and 25-case retrieval benchmark.
- `v0.3.0` — Telco Operations AI Agent, CRM/billing tools, and Human-in-the-Loop approval workflow.
- `v0.4.0` — FastAPI REST service, API test suite (20 tests total), and Docker/Compose support.
- `v1.0.0` — Production-ready release with architecture docs, benchmark report, and deployment guide.