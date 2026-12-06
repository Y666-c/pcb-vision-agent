"""Offline RAG retrieval benchmark comparing keyword-filtered, dense vector, and hybrid modes.

Evaluates:
- Hit Rate@1 and Hit Rate@3 on answerable cases (22 cases)
- Mean Reciprocal Rank (MRR) on answerable cases
- Abstention Accuracy (correct escalation to needs_review on out-of-scope / no-evidence cases, 8 cases)
- False Abstention Rate on answerable cases
- Mean retrieval latency (ms)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.kb_loader import load_knowledge_base
from src.rag.retriever import (
    DenseVectorRetriever,
    HybridFilteredRetriever,
    KeywordFilteredRetriever,
)

EVAL_CASES_PATH = PROJECT_ROOT / "eval" / "rag_eval_cases.json"
OUT_JSON_PATH = PROJECT_ROOT / "eval" / "week2_rag_benchmark.json"


def evaluate_retriever(retriever, cases: list[dict], top_k: int = 3) -> dict:
    """Evaluate a single retriever over all annotated test cases."""
    answerable = [c for c in cases if not c["expect_abstain"]]
    abstain_cases = [c for c in cases if c["expect_abstain"]]

    hit1 = 0
    hit3 = 0
    rr_sum = 0.0
    false_abstain = 0
    correct_abstain = 0
    latencies_ms: list[float] = []
    failure_details: list[dict] = []

    for case in cases:
        t0 = time.perf_counter()
        res = retriever.retrieve(
            query=case["query"],
            top_k=top_k,
            defect_class=case.get("defect_class"),
            product_class=case.get("product_class"),
            process_stage=case.get("process_stage"),
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if case["expect_abstain"]:
            if res.no_sufficient_evidence:
                correct_abstain += 1
            else:
                failure_details.append(
                    {
                        "case_id": case["case_id"],
                        "type": "missed_abstention",
                        "returned": res.chunk_ids,
                        "top1_score": res.hits[0].score if res.hits else None,
                    }
                )
            continue

        acceptable = set(case["acceptable_chunk_ids"])
        if res.no_sufficient_evidence:
            false_abstain += 1
            failure_details.append(
                {
                    "case_id": case["case_id"],
                    "type": "false_abstention",
                    "reason": res.escalation_reason,
                }
            )
            continue

        ids = res.chunk_ids
        if ids and ids[0] in acceptable:
            hit1 += 1
        if any(cid in acceptable for cid in ids[:top_k]):
            hit3 += 1
        else:
            failure_details.append(
                {
                    "case_id": case["case_id"],
                    "type": "miss_top3",
                    "expected": sorted(acceptable),
                    "returned": ids,
                }
            )
        for rank, cid in enumerate(ids[:top_k], start=1):
            if cid in acceptable:
                rr_sum += 1.0 / rank
                break

    n_ans = len(answerable)
    n_abs = len(abstain_cases)
    return {
        "retriever": retriever.name,
        "num_answerable": n_ans,
        "num_abstain": n_abs,
        "hit_rate_at_1": round(hit1 / n_ans, 4) if n_ans else 0.0,
        "hit_rate_at_3": round(hit3 / n_ans, 4) if n_ans else 0.0,
        "mrr": round(rr_sum / n_ans, 4) if n_ans else 0.0,
        "false_abstention_rate": round(false_abstain / n_ans, 4) if n_ans else 0.0,
        "abstention_accuracy": round(correct_abstain / n_abs, 4) if n_abs else 0.0,
        "abstention_fraction": f"{correct_abstain}/{n_abs}",
        "hit1_fraction": f"{hit1}/{n_ans}",
        "hit3_fraction": f"{hit3}/{n_ans}",
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "failures": failure_details,
    }


def format_markdown_table(results: list[dict]) -> str:
    lines = [
        "| Retriever | Hit@1 | Hit@3 | MRR | 无证据正确转人工率 | 可答误拒率 | Mean Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['retriever']}` | {r['hit_rate_at_1']*100:.1f}% ({r['hit1_fraction']}) | "
            f"{r['hit_rate_at_3']*100:.1f}% ({r['hit3_fraction']}) | {r['mrr']:.4f} | "
            f"{r['abstention_accuracy']*100:.1f}% ({r['abstention_fraction']}) | "
            f"{r['false_abstention_rate']*100:.1f}% | {r['mean_latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    chunks = load_knowledge_base()
    cases = json.loads(EVAL_CASES_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} verified knowledge chunks and {len(cases)} eval cases.")

    kw_ret = KeywordFilteredRetriever(chunks)
    print("Loading dense embedding model (BAAI/bge-small-zh-v1.5)...")
    dense_ret = DenseVectorRetriever(chunks, model_name="BAAI/bge-small-zh-v1.5")
    hybrid_ret = HybridFilteredRetriever(chunks, dense_retriever=dense_ret)

    results = [
        evaluate_retriever(kw_ret, cases, top_k=3),
        evaluate_retriever(dense_ret, cases, top_k=3),
        evaluate_retriever(hybrid_ret, cases, top_k=3),
    ]
    md_table = format_markdown_table(results)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_chunks": len(chunks),
        "num_eval_cases": len(cases),
        "embedding_model": dense_ret.model_name,
        "results": results,
        "markdown_table": md_table,
    }
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Week 2 Offline RAG Benchmark ===")
    print(md_table)
    for r in results:
        if r["failures"]:
            print(f"\n[{r['retriever']}] Failures ({len(r['failures'])}):")
            for f in r["failures"]:
                print(" ", f)
    print(f"\nSaved report -> {OUT_JSON_PATH}")


if __name__ == "__main__":
    main()
