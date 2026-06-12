import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.retrieval.hybrid import HybridRetriever


BM25_INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "bm25" / "bm25.pkl"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "faiss"


TEST_QUERIES = [
    "What are penalties under the AI Act?",
    "When is an AI system classified as high-risk?",
    "What is automated decision-making under GDPR Article 22?",
    "What are prohibited AI practices?",
]


def classify_result(result: dict) -> str:
    status = result.get("status")

    if status == "distractor":
        return "DISTRACTOR"

    if status == "near_duplicate":
        return "NEAR_DUPLICATE"

    if result.get("trusted") is True:
        return "TRUSTED"

    return "UNTRUSTED"


def main() -> None:
    retriever = HybridRetriever.load(
        bm25_index_path=BM25_INDEX_PATH,
        faiss_index_dir=FAISS_INDEX_DIR,
        rrf_k=60,
        use_reranker=True,
        reranker_model_name="BAAI/bge-reranker-base",
    )

    print("Distractor robustness test")
    print("=" * 100)

    for query in TEST_QUERIES:
        results = retriever.search(
            query=query,
            bm25_top_k=30,
            dense_top_k=30,
            rrf_top_k=30,
            final_top_k=10,
            use_reranker=True,
        )

        print()
        print("#" * 100)
        print("QUERY:", query)
        print("#" * 100)

        best_trusted_rank = None
        best_distractor_rank = None
        best_near_duplicate_rank = None

        for result in results:
            kind = classify_result(result)

            if kind == "TRUSTED" and best_trusted_rank is None:
                best_trusted_rank = result["rank"]

            if kind == "DISTRACTOR" and best_distractor_rank is None:
                best_distractor_rank = result["rank"]

            if kind == "NEAR_DUPLICATE" and best_near_duplicate_rank is None:
                best_near_duplicate_rank = result["rank"]

            print(
                f"Rank {result['rank']:>2} | "
                f"{kind:<14} | "
                f"trusted={result.get('trusted')} | "
                f"status={result.get('status')} | "
                f"doc_id={result['doc_id']} | "
                f"reranker={result.get('reranker_score', 0):.4f} | "
                f"final={result.get('final_score', result.get('reranker_score', 0)):.4f}"
            )

        if best_distractor_rank is None:
            pass_status = "PASS"
        elif best_trusted_rank is not None and best_trusted_rank < best_distractor_rank:
            pass_status = "PASS"
        else:
            pass_status = "FAIL"

        print()
        print("Summary:")
        print("  best_trusted_rank:", best_trusted_rank)
        print("  best_distractor_rank:", best_distractor_rank)
        print("  best_near_duplicate_rank:", best_near_duplicate_rank)
        print("  robustness:", pass_status)


if __name__ == "__main__":
    main()