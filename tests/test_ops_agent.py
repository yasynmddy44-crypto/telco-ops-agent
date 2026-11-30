from dataclasses import dataclass
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletionMessageParam

from telco_ops.agent import TelcoOperationsStore, TelcoOpsAgent
from telco_ops.rag import HybridPolicyRetriever, load_policy_directory


@dataclass(frozen=True)
class FakeChatResult:
    content: str


class FakeChatRouter:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.calls = 0

    async def chat(
        self,
        messages: list[ChatCompletionMessageParam],
    ) -> FakeChatResult:
        self.calls += 1
        return FakeChatResult(content=self._reply)


@pytest.fixture(scope="module")
def indexed_retriever() -> HybridPolicyRetriever:
    chunks = load_policy_directory(Path("data/policies"))
    retriever = HybridPolicyRetriever()
    retriever.index_chunks(chunks)
    return retriever


async def test_agent_auto_executes_refund_under_limit(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    store = TelcoOperationsStore()
    agent = TelcoOpsAgent(retriever=indexed_retriever, store=store)

    res = await agent.handle_request("I was billed twice, please refund CUST-101")

    assert res.refused is False
    assert res.citations[0] == "POL-BILL-01"
    assert res.action is not None
    assert res.action.status == "EXECUTED"
    assert res.action.requires_human_approval is False

    customer = store.get_customer("CUST-101")
    assert customer is not None
    assert customer.credit_balance == 35.0


async def test_agent_queues_large_refund_and_executes_after_approval(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    store = TelcoOperationsStore()
    agent = TelcoOpsAgent(retriever=indexed_retriever, store=store)

    res = await agent.handle_request("I was billed twice, please refund CUST-102")

    assert res.refused is False
    assert res.action is not None
    assert res.action.status == "PENDING_APPROVAL"
    assert res.action.requires_human_approval is True

    before = store.get_customer("CUST-102")
    assert before is not None
    assert before.credit_balance == 0.0

    approved = agent.review_action(
        res.action.action_id,
        approve=True,
        reviewer_note="Verified duplicate invoice",
    )
    assert approved.status == "APPROVED"

    after = store.get_customer("CUST-102")
    assert after is not None
    assert after.credit_balance == 85.0


async def test_agent_retention_promo_eligibility_and_rejection(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    store = TelcoOperationsStore()
    agent = TelcoOpsAgent(retriever=indexed_retriever, store=store)

    eligible_res = await agent.handle_request(
        "Please apply retention promo PROMO-RET-25 for CUST-101"
    )
    assert eligible_res.action is not None
    assert eligible_res.action.status == "PENDING_APPROVAL"

    rejected = agent.review_action(eligible_res.action.action_id, approve=False)
    assert rejected.status == "REJECTED"

    cust_101 = store.get_customer("CUST-101")
    assert cust_101 is not None
    assert "PROMO-RET-25" not in cust_101.active_promos

    ineligible_res = await agent.handle_request(
        "Please apply retention promo PROMO-RET-25 for CUST-102"
    )
    assert ineligible_res.action is not None
    assert ineligible_res.action.status == "DENIED"


async def test_agent_accidental_roaming_reversal_requires_approval(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    store = TelcoOperationsStore()
    agent = TelcoOpsAgent(retriever=indexed_retriever, store=store)

    res = await agent.handle_request(
        "Please reverse accidental border roaming charges for CUST-103"
    )
    assert res.refused is False
    assert res.citations[0] == "POL-ROAM-03"
    assert res.action is not None
    assert res.action.status == "PENDING_APPROVAL"
    assert res.action.amount == 60.0

    approved = agent.review_action(res.action.action_id, approve=True)
    assert approved.status == "APPROVED"

    cust_103 = store.get_customer("CUST-103")
    assert cust_103 is not None
    assert cust_103.credit_balance == 60.0


async def test_agent_refuses_out_of_domain_without_calling_llm_or_tools(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    store = TelcoOperationsStore()
    router = FakeChatRouter("Should never be called")
    agent = TelcoOpsAgent(retriever=indexed_retriever, store=store, llm_router=router)

    res = await agent.handle_request("How do I bake chocolate cake?")

    assert res.refused is True
    assert res.action is None
    assert res.used_llm is False
    assert router.calls == 0


async def test_agent_uses_llm_router_when_provided(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    store = TelcoOperationsStore()
    router = FakeChatRouter("Grounded summary citing [POL-ROAM-02].")
    agent = TelcoOpsAgent(retriever=indexed_retriever, store=store, llm_router=router)

    res = await agent.handle_request("What does ERR-ROAM-402 mean?")

    assert res.refused is False
    assert res.used_llm is True
    assert res.citations[0] == "POL-ROAM-02"
    assert res.answer == "Grounded summary citing [POL-ROAM-02]."
    assert router.calls == 1
