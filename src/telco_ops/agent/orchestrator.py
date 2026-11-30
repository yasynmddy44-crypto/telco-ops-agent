import re
from typing import Protocol

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field

from telco_ops.agent.models import ActionRecord, CustomerAccount
from telco_ops.agent.tools import TelcoOperationsStore
from telco_ops.rag.retriever import HybridPolicyRetriever, PolicyAnswer

CUSTOMER_ID_RE = re.compile(r"\b(CUST-\d+)\b", re.IGNORECASE)
DOLLAR_AMOUNT_RE = re.compile(r"\$(\d+(?:\.\d+)?)")

REFUND_KEYWORDS = ("refund", "duplicate", "twice", "double", "overcharge", "overcharged")
RETENTION_KEYWORDS = ("retention", "promo", "promo-ret-25", "discount", "churn")
ROAMING_KEYWORDS = ("roaming", "border", "accidental", "reversal", "tower")
ACTION_VERBS = (
    "refund",
    "apply",
    "activate",
    "reverse",
    "credit",
    "issue",
    "process",
    "give",
    "grant",
    "reimburse",
    "waive",
    "request",
)


class ChatResultLike(Protocol):
    @property
    def content(self) -> str: ...


class ChatRouter(Protocol):
    async def chat(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> ChatResultLike: ...


class AgentResponse(BaseModel):
    query: str
    customer_id: str | None = None
    answer: str
    refused: bool = False
    citations: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    action: ActionRecord | None = None
    used_llm: bool = False


class TelcoOpsAgent:
    """Grounded Telco Operations AI Agent combining Hybrid RAG, CRM tools, and HITL."""

    def __init__(
        self,
        retriever: HybridPolicyRetriever,
        store: TelcoOperationsStore,
        llm_router: ChatRouter | None = None,
    ) -> None:
        self.retriever = retriever
        self.store = store
        self.llm_router = llm_router

    def _extract_customer_id(self, query: str, customer_id: str | None) -> str | None:
        if customer_id:
            return customer_id.strip().upper()
        match = CUSTOMER_ID_RE.search(query)
        return match.group(1).upper() if match else None

    def _extract_amount(self, query: str) -> float | None:
        match = DOLLAR_AMOUNT_RE.search(query)
        return float(match.group(1)) if match else None

    def _select_and_execute_action(
        self,
        query: str,
        customer_id: str,
        policy_answer: PolicyAnswer,
        tools_used: list[str],
    ) -> ActionRecord | None:
        lower_query = query.lower()
        top_policy = policy_answer.citations[0] if policy_answer.citations else ""
        has_action_intent = any(verb in lower_query for verb in ACTION_VERBS)
        if not has_action_intent:
            return None

        amount = self._extract_amount(query)

        if top_policy == "POL-BILL-01" or any(k in lower_query for k in REFUND_KEYWORDS):
            tools_used.append("billing.request_duplicate_charge_refund")
            return self.store.request_duplicate_charge_refund(customer_id, amount=amount)

        if top_policy == "POL-RET-01" or any(k in lower_query for k in RETENTION_KEYWORDS):
            tools_used.append("retention.request_retention_promo")
            return self.store.request_retention_promo(customer_id)

        if top_policy == "POL-ROAM-03" or any(k in lower_query for k in ROAMING_KEYWORDS):
            tools_used.append("roaming.request_accidental_roaming_credit")
            return self.store.request_accidental_roaming_credit(customer_id, amount=amount)

        return None

    def _build_deterministic_answer(
        self,
        policy_answer: PolicyAnswer,
        customer: CustomerAccount | None,
        action: ActionRecord | None,
    ) -> str:
        parts = [policy_answer.answer]
        if customer is not None:
            parts.append(
                f"Account checked: {customer.customer_id} ({customer.full_name}, "
                f"plan={customer.plan_code}, tenure={customer.tenure_months}m)."
            )
        if action is not None:
            parts.append(
                f"Action {action.action_id} [{action.status}] under [{action.policy_id}]: "
                f"{action.reason}"
            )
        return " ".join(parts)

    async def handle_request(
        self,
        query: str,
        customer_id: str | None = None,
    ) -> AgentResponse:
        """Process a customer or operator request with policy grounding and HITL guardrails."""
        resolved_customer_id = self._extract_customer_id(query, customer_id)
        tools_used = ["rag.hybrid_policy_retriever"]

        policy_answer = self.retriever.answer_with_citations(query, top_k=3)
        if policy_answer.refused:
            return AgentResponse(
                query=query,
                customer_id=resolved_customer_id,
                answer=policy_answer.answer,
                refused=True,
                citations=[],
                tools_used=tools_used,
                action=None,
                used_llm=False,
            )

        customer: CustomerAccount | None = None
        action: ActionRecord | None = None
        if resolved_customer_id is not None:
            tools_used.append("crm.get_customer")
            customer = self.store.get_customer(resolved_customer_id)
            action = self._select_and_execute_action(
                query=query,
                customer_id=resolved_customer_id,
                policy_answer=policy_answer,
                tools_used=tools_used,
            )

        draft_answer = self._build_deterministic_answer(policy_answer, customer, action)
        final_answer = draft_answer
        used_llm = False

        if self.llm_router is not None:
            messages: list[ChatCompletionMessageParam] = [
                {
                    "role": "system",
                    "content": (
                        "You are a Telco Operations AI Agent. Summarize the verified policy "
                        "and tool execution outcome concisely. Preserve all policy citation "
                        "codes, action IDs, and approval statuses exactly as provided."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Customer request: {query}\n"
                        f"Grounded facts and action status: {draft_answer}"
                    ),
                },
            ]
            llm_result = await self.llm_router.chat(messages)
            final_answer = llm_result.content
            used_llm = True

        return AgentResponse(
            query=query,
            customer_id=resolved_customer_id,
            answer=final_answer,
            refused=False,
            citations=policy_answer.citations,
            tools_used=tools_used,
            action=action,
            used_llm=used_llm,
        )

    def review_action(
        self,
        action_id: str,
        *,
        approve: bool,
        reviewer_note: str = "",
    ) -> ActionRecord:
        """Approve or reject a pending Human-in-the-Loop action."""
        return self.store.review_action(
            action_id,
            approve=approve,
            reviewer_note=reviewer_note,
        )
