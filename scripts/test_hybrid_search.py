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
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Trusted: {result['trusted']}")
        print(f"Title: {result['title']}")
        print(f"Sources: {result['sources']}")
        print(f"Original ranks: {result['original_ranks']}")
        print(f"Original scores: {result['original_scores']}")
        print()
        print(result["text"][:1000])
        print()


def main() -> None:
    retriever = HybridRetriever.load(
        bm25_index_path=BM25_INDEX_PATH,
        faiss_index_dir=FAISS_INDEX_DIR,
        rrf_k=60,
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
            bm25_top_k=20,
            dense_top_k=20,
            final_top_k=10,
        )

        print_results(results)


if __name__ == "__main__":
    main()