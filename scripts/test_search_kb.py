import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.tools.search_kb import search_kb


def main() -> None:
    query = "What are penalties under the AI Act?"

    output = search_kb(query=query, top_k=5)

    print("Tool:", output["tool"])
    print("Query:", output["query"])
    print("Top K:", output["top_k"])
    print("Error:", output["error"])
    print()

    for result in output["results"]:
        print("=" * 100)
        print("Rank:", result["rank"])
        print("Doc ID:", result["doc_id"])
        print("Chunk ID:", result["chunk_id"])
        print("Trusted:", result["trusted"])
        print("Status:", result.get("status"))
        print("Reranker Score:", result.get("reranker_score"))
        print("Final Score:", result.get("final_score"))
        print()
        print(result["text"][:800])


if __name__ == "__main__":
    main()