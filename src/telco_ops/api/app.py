from pathlib import Path

from fastapi import FastAPI, HTTPException

from telco_ops.agent import (
    ActionRecord,
    AgentResponse,
    CustomerAccount,
    TelcoOperationsStore,
    TelcoOpsAgent,
)
from telco_ops.api.schemas import HealthResponse, QueryRequest, ReviewActionRequest
from telco_ops.rag import HybridPolicyRetriever, load_policy_directory

API_VERSION = "0.4.0"


def _resolve_policies_dir(policies_dir: Path | None = None) -> Path:
    if policies_dir is not None:
        return policies_dir
    cwd_path = Path("data/policies")
    if cwd_path.exists():
        return cwd_path
    return Path(__file__).resolve().parents[3] / "data" / "policies"


def create_app(
    agent: TelcoOpsAgent | None = None,
    policies_dir: Path | None = None,
) -> FastAPI:
    """Build and configure the Telco Ops Agent FastAPI application."""
    indexed_policies = 0
    if agent is None:
        resolved_dir = _resolve_policies_dir(policies_dir)
        chunks = load_policy_directory(resolved_dir)
        retriever = HybridPolicyRetriever()
        indexed_policies = retriever.index_chunks(chunks)
        store = TelcoOperationsStore()
        active_agent = TelcoOpsAgent(retriever=retriever, store=store)
    else:
        active_agent = agent

    app = FastAPI(
        title="Telco Ops AI Agent API",
        version=API_VERSION,
        description=(
            "Hybrid RAG + Operations AI Agent with Human-in-the-Loop (HITL) approval guardrails."
        ),
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            indexed_policies=indexed_policies,
            version=API_VERSION,
        )

    @app.post("/agent/query", response_model=AgentResponse, tags=["agent"])
    async def query_agent(payload: QueryRequest) -> AgentResponse:
        return await active_agent.handle_request(
            query=payload.query,
            customer_id=payload.customer_id,
        )

    @app.get("/customers/{customer_id}", response_model=CustomerAccount, tags=["crm"])
    def get_customer(customer_id: str) -> CustomerAccount:
        customer = active_agent.store.get_customer(customer_id.strip().upper())
        if customer is None:
            raise HTTPException(status_code=404, detail=f"Customer not found: {customer_id}")
        return customer

    @app.get("/actions/pending", response_model=list[ActionRecord], tags=["hitl"])
    def list_pending_actions() -> list[ActionRecord]:
        return active_agent.store.list_pending_actions()

    @app.post("/actions/{action_id}/review", response_model=ActionRecord, tags=["hitl"])
    def review_action(action_id: str, payload: ReviewActionRequest) -> ActionRecord:
        try:
            return active_agent.review_action(
                action_id.strip().upper(),
                approve=payload.approve,
                reviewer_note=payload.reviewer_note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
