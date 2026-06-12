import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class DenseRetriever:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        index: faiss.Index | None = None,
        embeddings: np.ndarray | None = None,
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = index
        self.embeddings = embeddings

    def build_index(self, batch_size: int = 32) -> None:
        texts = [chunk["text"] for chunk in self.chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = embeddings.astype("float32")

        dimension = embeddings.shape[1]

        # IndexFlatIP = inner product.
        # Если embeddings нормализованы, inner product = cosine similarity.
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self.embeddings = embeddings
        self.index = index

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if self.index is None:
            raise ValueError("FAISS index is not built or loaded.")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:
                continue

            chunk = self.chunks[int(idx)]

            results.append(
                {
                    "rank": rank,
                    "score": float(score),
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

    def save(self, output_dir: str | Path) -> None:
        if self.index is None:
            raise ValueError("Cannot save: FAISS index is not built.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(output_dir / "faiss.index"))

        with (output_dir / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

        metadata = {
            "model_name": self.model_name,
            "num_chunks": len(self.chunks),
        }

        with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(input_dir: str | Path) -> "DenseRetriever":
        input_dir = Path(input_dir)

        index = faiss.read_index(str(input_dir / "faiss.index"))

        with (input_dir / "chunks.json").open("r", encoding="utf-8") as f:
            chunks = json.load(f)

        with (input_dir / "metadata.json").open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        return DenseRetriever(
            chunks=chunks,
            model_name=metadata["model_name"],
            index=index,
        )
