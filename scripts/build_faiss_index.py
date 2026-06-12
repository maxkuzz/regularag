import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.retrieval.dense import DenseRetriever


CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "faiss"


def load_chunks(path: Path) -> list[dict]:
    chunks = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    return chunks


def main() -> None:
    chunks = load_chunks(CHUNKS_PATH)

    print(f"Loaded chunks: {len(chunks)}")

    retriever = DenseRetriever(chunks)
    retriever.build_index(batch_size=32)
    retriever.save(FAISS_INDEX_DIR)

    print(f"Saved FAISS index to {FAISS_INDEX_DIR}")


if __name__ == "__main__":
    main()