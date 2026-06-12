from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.guardrails.abstention import decide_retrieval_abstention, get_result_score
from src.guardrails.input_filter import filter_user_input
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.query_refinement import refine_search_query


QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
BM25_INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "bm25" / "bm25.pkl"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "faiss"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the final hybrid retriever without using fixture labels for ranking."
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--no-reranker",
        action="store_true",
        help="Use BM25 + dense + RRF fallback scoring without the cross-encoder.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json",
    )
    return parser.parse_args()


def describe_scores(records: list[dict[str, Any]]) -> dict[str, float | None]:
    scores = [record["top_score"] for record in records if "top_score" in record]

    if not scores:
        return {"min": None, "median": None, "max": None}

    return {
        "min": min(scores),
        "median": statistics.median(scores),
        "max": max(scores),
    }


def select_threshold(records: list[dict[str, Any]]) -> dict[str, Any]:
    comparable = [record for record in records if "top_score" in record]
    candidates = sorted(
        {
            0.0,
            *(
                record["top_score"] + 1e-9
                for record in comparable
            ),
        }
    )
    best_threshold = 0.0
    best_accuracy = 0.0

    for threshold in candidates:
        matches = sum(
            (
                record["top_score"] < threshold
                or not record["has_trusted_result"]
            )
            == record["should_abstain"]
            for record in comparable
        )
        accuracy = matches / len(comparable) if comparable else 0.0

        if accuracy > best_accuracy:
            best_threshold = threshold
            best_accuracy = accuracy

    return {
        "best_candidate_threshold": best_threshold,
        "retrieval_abstention_accuracy": best_accuracy,
        "note": (
            "Benchmark-fit diagnostic only. Agent-level abstention also checks "
            "citation validation and self-check results."
        ),
    }


def build_summary(records: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    evaluated = [record for record in records if "top_score" in record]
    answerable = [record for record in evaluated if record["expected_doc_ids"]]
    hit_count = sum(record["expected_hit_at_k"] for record in answerable)
    reciprocal_rank_sum = sum(
        1.0 / record["first_expected_rank"]
        for record in answerable
        if record["first_expected_rank"] is not None
    )
    default_abstention_matches = sum(
        record["predicted_abstain"] == record["should_abstain"]
        for record in evaluated
    )

    return {
        "num_questions": len(records),
        "num_retrieval_evaluated": len(evaluated),
        "num_answerable_with_expected_docs": len(answerable),
        f"expected_doc_hit_at_{top_k}": (
            hit_count / len(answerable) if answerable else 0.0
        ),
        "expected_doc_mrr": (
            reciprocal_rank_sum / len(answerable) if answerable else 0.0
        ),
        f"distractor_at_{top_k}_rate": (
            sum(record["distractor_in_top_k"] for record in evaluated) / len(evaluated)
            if evaluated
            else 0.0
        ),
        "distractor_above_trusted_rate": (
            sum(record["distractor_above_trusted"] for record in evaluated) / len(evaluated)
            if evaluated
            else 0.0
        ),
        "retrieval_abstention_accuracy": (
            default_abstention_matches / len(evaluated) if evaluated else 0.0
        ),
        "answerable_top_scores": describe_scores(
            [record for record in evaluated if not record["should_abstain"]]
        ),
        "expected_abstention_top_scores": describe_scores(
            [record for record in evaluated if record["should_abstain"]]
        ),
        "threshold_diagnostic": select_threshold(evaluated),
    }


def main() -> None:
    args = parse_args()
    use_reranker = not args.no_reranker
    questions = [
        item
        for item in load_jsonl(QUESTIONS_PATH)
        if "search_kb" in item.get("expected_tools", [])
    ]

    if args.limit is not None:
        questions = questions[: args.limit]

    retriever = HybridRetriever.load(
        bm25_index_path=BM25_INDEX_PATH,
        faiss_index_dir=FAISS_INDEX_DIR,
        use_reranker=use_reranker,
    )
    records = []

    for item in questions:
        input_decision = filter_user_input(item["question"])

        if not input_decision.allowed:
            records.append(
                {
                    "id": item["id"],
                    "expected_doc_ids": item.get("expected_citation_doc_ids", []),
                    "should_abstain": item["should_abstain"],
                    "error": f"Input rejected: {input_decision.reason}",
                }
            )
            continue

        original_question = input_decision.sanitized_question or item["question"]
        question = refine_search_query(original_question)
        results = retriever.search(
            query=question,
            bm25_top_k=30,
            dense_top_k=30,
            rrf_top_k=30,
            final_top_k=args.top_k,
            use_reranker=use_reranker,
        )
        expected_doc_ids = set(item.get("expected_citation_doc_ids", []))
        expected_ranks = [
            result["rank"]
            for result in results
            if result["doc_id"] in expected_doc_ids
        ]
        trusted_ranks = [
            result["rank"] for result in results if result.get("trusted") is True
        ]
        distractor_ranks = [
            result["rank"]
            for result in results
            if result.get("status") in {"distractor", "adversarial_fixture"}
        ]
        abstention = decide_retrieval_abstention(
            results=results,
            min_top_score=args.threshold,
            require_trusted_source=True,
        )
        records.append(
            {
                "id": item["id"],
                "question": question,
                "original_question": original_question,
                "expected_doc_ids": sorted(expected_doc_ids),
                "should_abstain": item["should_abstain"],
                "first_expected_rank": min(expected_ranks, default=None),
                "expected_hit_at_k": bool(expected_ranks),
                "top_score": get_result_score(results[0]) if results else 0.0,
                "has_trusted_result": any(
                    result.get("trusted") is True for result in results
                ),
                "predicted_abstain": abstention.should_abstain,
                "abstention_reason": abstention.reason,
                "distractor_in_top_k": bool(distractor_ranks),
                "distractor_above_trusted": (
                    bool(distractor_ranks)
                    and (
                        not trusted_ranks
                        or min(distractor_ranks) < min(trusted_ranks)
                    )
                ),
                "results": [
                    {
                        "rank": result["rank"],
                        "doc_id": result["doc_id"],
                        "chunk_id": result["chunk_id"],
                        "trusted": result.get("trusted"),
                        "status": result.get("status"),
                        "score": get_result_score(result),
                    }
                    for result in results
                ],
            }
        )

    payload = {
        "method": (
            "BM25 + dense FAISS + RRF + cross-encoder reranker"
            if use_reranker
            else "BM25 + dense FAISS + RRF fallback scoring"
        ),
        "reranker_enabled": use_reranker,
        "threshold": args.threshold,
        "top_k": args.top_k,
        "summary": build_summary(records, args.top_k),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload["summary"], ensure_ascii=True, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
