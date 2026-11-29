import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from telco_ops.rag import HybridPolicyRetriever, SearchMode, load_policy_directory


class EvalCase(TypedDict):
    query: str
    expected_policy_id: str | None
    category: str


@dataclass(frozen=True)
class ModeMetrics:
    mode: SearchMode
    recall_at_1: float
    recall_at_3: float
    mrr: float
    refusal_accuracy: float


def evaluate_mode(
    retriever: HybridPolicyRetriever,
    cases: list[EvalCase],
    mode: SearchMode,
) -> ModeMetrics:
    in_domain = [c for c in cases if c["expected_policy_id"] is not None]
    out_of_domain = [c for c in cases if c["expected_policy_id"] is None]

    hits_at_1 = 0
    hits_at_3 = 0
    rr_sum = 0.0

    for case in in_domain:
        expected = case["expected_policy_id"]
        results = retriever.search(case["query"], top_k=5, mode=mode, apply_threshold=True)
        ids = [item.policy_id for item in results]

        if ids and ids[0] == expected:
            hits_at_1 += 1
        if expected in ids[:3]:
            hits_at_3 += 1
        if expected in ids:
            rr_sum += 1.0 / (ids.index(expected) + 1)

    correct_refusals = 0
    for case in out_of_domain:
        results = retriever.search(case["query"], top_k=3, mode=mode, apply_threshold=True)
        if not results:
            correct_refusals += 1

    total_in = len(in_domain)
    total_out = len(out_of_domain)
    return ModeMetrics(
        mode=mode,
        recall_at_1=hits_at_1 / total_in if total_in else 0.0,
        recall_at_3=hits_at_3 / total_in if total_in else 0.0,
        mrr=rr_sum / total_in if total_in else 0.0,
        refusal_accuracy=correct_refusals / total_out if total_out else 0.0,
    )


def format_markdown_table(metrics_list: list[ModeMetrics]) -> str:
    lines = [
        "# Hybrid RAG Retrieval Benchmark (Qdrant Dense vs BM25 vs RRF Hybrid)",
        "",
        "| Search Mode | Recall@1 | Recall@3 | MRR | Out-of-Domain Refusal |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics_list:
        lines.append(
            f"| `{m.mode}` | {m.recall_at_1:.1%} | {m.recall_at_3:.1%} "
            f"| {m.mrr:.3f} | {m.refusal_accuracy:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    policies_dir = Path("data/policies")
    dataset_path = Path("evals/rag_golden.json")
    report_path = Path("evals/rag_benchmark_results.md")

    chunks = load_policy_directory(policies_dir)
    retriever = HybridPolicyRetriever()
    retriever.index_chunks(chunks)

    cases: list[EvalCase] = json.loads(dataset_path.read_text(encoding="utf-8"))
    modes: list[SearchMode] = ["dense", "sparse", "hybrid"]
    results = [evaluate_mode(retriever, cases, mode) for mode in modes]

    markdown = format_markdown_table(results)
    report_path.write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
