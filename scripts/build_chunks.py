import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.ingestion.chunking import build_chunks_for_document
from src.guardrails.access_policy import PUBLIC_ASSISTANT_CONTEXT, can_access_document


DOCUMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"


def load_documents(path: Path) -> list[dict]:
    documents = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            documents.append(json.loads(line))

    return documents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=384,
        help="Chunk size in tokens.",
    )

    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=96,
        help="Chunk overlap in tokens.",
    )

    parser.add_argument(
        "--tokenizer",
        type=str,
        default="BAAI/bge-small-en-v1.5",
        help="Tokenizer name from Hugging Face.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/chunks.jsonl",
        help="Output JSONL path.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    documents = load_documents(DOCUMENTS_PATH)

    all_chunks = []
    excluded_documents = []

    for document in tqdm(documents, desc="Building chunks"):
        if not can_access_document(document, PUBLIC_ASSISTANT_CONTEXT):
            excluded_documents.append(document["doc_id"])
            continue

        chunks = build_chunks_for_document(
            document,
            tokenizer_name=args.tokenizer,
            chunk_size_tokens=args.chunk_size,
            chunk_overlap_tokens=args.chunk_overlap,
        )
        all_chunks.extend(chunks)

    with output_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(all_chunks)}")
    print(f"Excluded non-public documents: {len(excluded_documents)}")
    for doc_id in excluded_documents:
        print(f"  - {doc_id}")
    print(f"Chunk size: {args.chunk_size} tokens")
    print(f"Chunk overlap: {args.chunk_overlap} tokens")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Saved chunks to {output_path}")


if __name__ == "__main__":
    main()
