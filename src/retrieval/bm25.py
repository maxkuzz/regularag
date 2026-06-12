import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


def simple_tokenize(text: str) -> list[str]:
    """
    Simple tokenizer for BM25.
    Lowercases text and keeps alphanumeric tokens.
    """
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self.tokenized_corpus = [
            simple_tokenize(chunk["text"]) for chunk in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        tokenized_query = simple_tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results = []

        for rank, idx in enumerate(ranked_indices, start=1):
            chunk = self.chunks[idx]

            results.append(
                {
                    "rank": rank,
                    "score": float(scores[idx]),
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "source_url": chunk.get("source_url"),
                    "trusted": chunk.get("trusted", False),
                    "status": chunk.get("status"),
                    "classification": chunk.get("classification", "public"),
                    "allowed_roles": chunk.get("allowed_roles", []),
                    "text": chunk["text"],
                }
            )

        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "BM25Retriever":
        path = Path(path)

        with path.open("rb") as f:
            return pickle.load(f)
