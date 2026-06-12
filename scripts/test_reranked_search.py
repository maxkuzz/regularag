import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.retrieval.hybrid import HybridRetriever


BM25_INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "bm25" / "bm25.pkl"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "faiss"


def print_results(results: list[dict]) -> None:
    for result in results:
        print("=" * 100)
        print(f"Rank: {result['rank']}")

        if "reranker_score" in result:
            print(f"Reranker Score: {result['reranker_score']:.6f}")

        if "pre_rerank_rank" in result:
            print(f"Pre-rerank Rank: {result['pre_rerank_rank']}")

        if "pre_rerank_rrf_score" in result:
            print(f"Pre-rerank RRF Score: {result['pre_rerank_rrf_score']:.6f}")

        print(f"Doc ID: {result['doc_id']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Trusted: {result['trusted']}")
        print(f"Title: {result['title']}")
        print(f"Sources: {result.get('sources')}")
        print(f"Original ranks: {result.get('original_ranks')}")
        print(f"Original scores: {result.get('original_scores')}")
        print()
        print(result["text"][:1200])
        print()


def main() -> None:
    retriever = HybridRetriever.load(
        bm25_index_path=BM25_INDEX_PATH,
        faiss_index_dir=FAISS_INDEX_DIR,
        rrf_k=60,
        use_reranker=True,
        reranker_model_name="BAAI/bge-reranker-base",
    )

    queries = [
        "What are the obligations of providers of high-risk AI systems?",
        "What is automated decision-making under GDPR Article 22?",
        "When is an AI system classified as high-risk?",
        "What are prohibited AI practices?",
        "What are penalties under the AI Act?",
        "Can an AI hiring tool be considered high-risk?",
        "Can we train an AI model on personal data based on legitimate interest?",
    ]

    for query in queries:
        print("\n" + "#" * 100)
        print("QUERY:", query)
        print("#" * 100)

        results = retriever.search(
            query=query,
            bm25_top_k=30,
            dense_top_k=30,
            rrf_top_k=30,
            final_top_k=5,
            use_reranker=True,
        )
        print_results(results)


if __name__ == "__main__":
    main()