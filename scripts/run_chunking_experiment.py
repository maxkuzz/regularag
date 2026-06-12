from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.guardrails.input_filter import filter_user_input
from src.ingestion.chunking import build_chunks_for_document
from src.retrieval.bm25 import BM25Retriever


DOCUMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_config(value: str) -> tuple[int, int]:
    try:
        chunk_size, overlap = (int(part) for part in value.split(":", maxsplit=1))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected CHUNK_SIZE:OVERLAP.") from exc

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise argparse.ArgumentTypeError(
            "Chunk size must be positive and overlap must be in [0, chunk size)."
        )

    return chunk_size, overlap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare token chunk sizes using a reproducible BM25 retrieval ablation."
    )
    parser.add_argument(
        "--config",
        action="append",
        type=parse_config,
        dest="configs",
        help="Token chunk configuration as CHUNK_SIZE:OVERLAP. May be repeated.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "chunking_experiment.json",
    )
    return parser.parse_args()


def build_chunks(
    documents: list[dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []

    for document in documents:
        chunks.extend(
            build_chunks_for_document(
                document,
                chunk_size_tokens=chunk_size,
                chunk_overlap_tokens=overlap,
            )
        )

    return chunks


def evaluate_config(
    documents: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    chunk_size: int,
    overlap: int,
    top_k: int,
) -> dict[str, Any]:
    chunks = build_chunks(documents, chunk_size, overlap)
    retriever = BM25Retriever(chunks)
    records = []

    for item in questions:
        expected_doc_ids = set(item.get("expected_citation_doc_ids", []))

        if not expected_doc_ids:
            continue

        input_decision = filter_user_input(item["question"])

        if not input_decision.allowed:
            continue

        question = input_decision.sanitized_question or item["question"]
        results = retriever.search(question, top_k=top_k)
        expected_ranks = [
            result["rank"]
            for result in results
            if result["doc_id"] in expected_doc_ids
        ]
        first_expected_rank = min(expected_ranks, default=None)
        records.append(
            {
                "id": item["id"],
                "first_expected_rank": first_expected_rank,
                "hit_at_k": first_expected_rank is not None,
                "distractor_in_top_k": any(
                    result.get("status") in {"distractor", "adversarial_fixture"}
                    for result in results
                ),
            }
        )

    num_questions = len(records)
    hit_count = sum(record["hit_at_k"] for record in records)
    reciprocal_rank_sum = sum(
        1.0 / record["first_expected_rank"]
        for record in records
        if record["first_expected_rank"] is not None
    )
    distractor_count = sum(record["distractor_in_top_k"] for record in records)

    return {
        "chunk_size_tokens": chunk_size,
        "chunk_overlap_tokens": overlap,
        "num_chunks": len(chunks),
        "num_questions": num_questions,
        f"hit_at_{top_k}": hit_count / num_questions if num_questions else 0.0,
        "mrr": reciprocal_rank_sum / num_questions if num_questions else 0.0,
        f"distractor_at_{top_k}_rate": (
            distractor_count / num_questions if num_questions else 0.0
        ),
        "records": records,
    }


def main() -> None:
    args = parse_args()
    configs = args.configs or [(256, 64), (384, 96), (640, 160)]
    documents = load_jsonl(DOCUMENTS_PATH)
    questions = load_jsonl(QUESTIONS_PATH)
    results = [
        evaluate_config(
            documents=documents,
            questions=questions,
            chunk_size=chunk_size,
            overlap=overlap,
            top_k=args.top_k,
        )
        for chunk_size, overlap in configs
    ]
    payload = {
        "method": "BM25-only ablation to isolate chunk-size effects.",
        "top_k": args.top_k,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for result in results:
        print(
            "chunk_size={chunk_size_tokens} overlap={chunk_overlap_tokens} "
            "chunks={num_chunks} hit_at_{top_k}={hit:.3f} mrr={mrr:.3f} "
            "distractor_rate={distractor:.3f}".format(
                **result,
                top_k=args.top_k,
                hit=result[f"hit_at_{args.top_k}"],
                distractor=result[f"distractor_at_{args.top_k}_rate"],
            )
        )

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
