import json
from pathlib import Path
from typing import TypedDict

import pytest

from telco_ops.rag import (
    REFUSAL_MESSAGE,
    HybridPolicyRetriever,
    load_policy_directory,
)


class _GoldenCase(TypedDict):
    query: str
    expected_policy_id: str | None
    category: str


@pytest.fixture(scope="module")
def indexed_retriever() -> HybridPolicyRetriever:
    chunks = load_policy_directory(Path("data/policies"))
    retriever = HybridPolicyRetriever()
    count = retriever.index_chunks(chunks)
    assert count == 16
    return retriever


def test_load_policy_directory_parses_all_sections() -> None:
    chunks = load_policy_directory(Path("data/policies"))
    policy_ids = {chunk.policy_id for chunk in chunks}

    assert len(chunks) == 16
    assert "POL-BILL-01" in policy_ids
    assert "POL-ROAM-02" in policy_ids
    assert "POL-SLA-04" in policy_ids


def test_hybrid_retrieves_exact_error_and_sla_codes(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    roam_answer = indexed_retriever.answer_with_citations("What does ERR-ROAM-402 mean?")
    assert roam_answer.refused is False
    assert roam_answer.citations[0] == "POL-ROAM-02"

    sla_answer = indexed_retriever.answer_with_citations("Explain SLA-B2B-999.")
    assert sla_answer.refused is False
    assert sla_answer.citations[0] == "POL-SLA-02"


def test_hybrid_retrieves_semantic_paraphrase(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    answer = indexed_retriever.answer_with_citations(
        "I was overcharged twice and want to be reimbursed."
    )
    assert answer.refused is False
    assert answer.citations[0] == "POL-BILL-01"


def test_hybrid_refuses_out_of_domain_queries(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    answer = indexed_retriever.answer_with_citations("How do I bake chocolate cake?")
    assert answer.refused is True
    assert answer.citations == []
    assert answer.answer == REFUSAL_MESSAGE


def test_hybrid_outperforms_dense_on_golden_dataset(
    indexed_retriever: HybridPolicyRetriever,
) -> None:
    cases: list[_GoldenCase] = json.loads(Path("evals/rag_golden.json").read_text(encoding="utf-8"))
    in_domain = [c for c in cases if c["expected_policy_id"] is not None]
    out_of_domain = [c for c in cases if c["expected_policy_id"] is None]

    dense_hits = 0
    hybrid_hits = 0
    for case in in_domain:
        expected = case["expected_policy_id"]
        dense_ids = [r.policy_id for r in indexed_retriever.search(case["query"], 3, "dense")]
        hybrid_ids = [r.policy_id for r in indexed_retriever.search(case["query"], 3, "hybrid")]
        if expected in dense_ids:
            dense_hits += 1
        if expected in hybrid_ids:
            hybrid_hits += 1

    dense_recall = dense_hits / len(in_domain)
    hybrid_recall = hybrid_hits / len(in_domain)

    assert hybrid_recall >= 0.90
    assert hybrid_recall > dense_recall

    for case in out_of_domain:
        assert indexed_retriever.answer_with_citations(case["query"]).refused is True
