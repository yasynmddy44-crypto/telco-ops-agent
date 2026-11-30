# Telco Ops AI Agent (`telco-ops-agent`)

Production-oriented **Telco Operations AI Agent** built with Python 3.12, `uv`, **Qdrant Hybrid Search (Dense + BM25 RRF)**, multi-provider LLM routing with retry/fallback, and **Human-in-the-Loop (HITL)** policy guardrails.

## Architecture

1. **Multi-Provider LLM Router (`src/telco_ops/llm_router.py`)**
   - Supports OpenAI-compatible providers (`groq`, `avalai`, etc.) via Pydantic Settings.
   - Exponential-backoff retries with `tenacity` and automatic fallback to a secondary provider on rate limits or transient failures.

2. **Hybrid RAG Engine (`src/telco_ops/rag/`)**
   - Section-aware Markdown policy chunker across 16 Telco policies (`data/policies/`).
   - **Qdrant** hybrid retrieval combining **Dense** semantic vectors + **BM25** sparse vectors fused with **Reciprocal Rank Fusion (RRF)**.
   - Built-in **out-of-domain refusal guardrail** with strict policy citations (`[POL-...]`).
   - Golden evaluation suite (`evals/rag_golden.json`) and reproducible benchmark (`evals/rag_benchmark_results.md`).

3. **Operations Agent & HITL Guardrails (`src/telco_ops/agent/`)**
   - Connects Hybrid RAG policy grounding with CRM/billing tools (`TelcoOperationsStore`).
   - Enforces policy thresholds automatically:
     - `POL-BILL-01`: Duplicate charge refunds `< $50` execute automatically; `>= $50` queue for mandatory supervisor approval (`PENDING_APPROVAL`).
     - `POL-RET-01`: Verifies churn risk (`>= 0.65`) and tenure (`> 12m`) before queueing `PROMO-RET-25` for human approval.
     - `POL-ROAM-03`: Validates `$75` cap on accidental border roaming reversals before queueing for supervisor review.

## Quickstart

```bash
uv sync --all-groups
uv run python evals/benchmark_rag.py
uv run ruff check .
uv run mypy src tests
uv run pytest -v
```

## Project Milestones

- `v0.1.0` — Project scaffold, multi-provider LLM router with retry/fallback, and GitHub Actions CI.
- `v0.2.0` — Qdrant Hybrid RAG (Dense + BM25 RRF), refusal guardrail, and 25-case retrieval benchmark.
- `v0.3.0` — Telco Operations AI Agent, CRM/billing tools, and Human-in-the-Loop approval workflow.