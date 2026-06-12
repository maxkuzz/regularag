import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.retrieval.bm25 import BM25Retriever


CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
BM25_INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "bm25" / "bm25.pkl"


def load_chunks(path: Path) -> list[dict]:
    chunks = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    return chunks


def main() -> None:
    chunks = load_chunks(CHUNKS_PATH)

    print(f"Loaded chunks: {len(chunks)}")

    retriever = BM25Retriever(chunks)
    retriever.save(BM25_INDEX_PATH)

    print(f"Saved BM25 index to {BM25_INDEX_PATH}")


if __name__ == "__main__":
    main()