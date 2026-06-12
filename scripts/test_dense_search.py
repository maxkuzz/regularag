import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.retrieval.dense import DenseRetriever


FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "faiss"


def print_results(results: list[dict]) -> None:
    for result in results:
        print("=" * 100)
        print(f"Rank: {result['rank']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Trusted: {result['trusted']}")
        print(f"Title: {result['title']}")
        print()
        print(result["text"][:1000])
        print()


def main() -> None:
    retriever = DenseRetriever.load(FAISS_INDEX_DIR)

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

        results = retriever.search(query, top_k=5)
        print_results(results)


if __name__ == "__main__":
    main()