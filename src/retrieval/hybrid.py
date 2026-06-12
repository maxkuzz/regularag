from pathlib import Path
from typing import Any

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.reranker import Reranker, adjust_score
from src.retrieval.rrf import reciprocal_rank_fusion
from src.retrieval.filters import filter_search_results

class HybridRetriever:
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ):
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k
        self.reranker = reranker

    def search(
        self,
        query: str,
        bm25_top_k: int = 30,
        dense_top_k: int = 30,
        rrf_top_k: int = 20,
        final_top_k: int = 5,
        use_reranker: bool = True,
        retrieval_mode: str = "hybrid",
    ) -> list[dict[str, Any]]:
        dense_results = self.dense_retriever.search(
            query=query,
            top_k=dense_top_k,
        )

        if retrieval_mode == "dense":
            candidate_results = dense_results
        elif retrieval_mode == "hybrid":
            bm25_results = self.bm25_retriever.search(
                query=query,
                top_k=bm25_top_k,
            )
            candidate_results = reciprocal_rank_fusion(
                ranked_lists=[
                    ("bm25", bm25_results),
                    ("dense", dense_results),
                ],
                k=self.rrf_k,
                top_k=rrf_top_k,
            )
        else:
            raise ValueError(
                "retrieval_mode must be either 'hybrid' or 'dense', "
                f"got {retrieval_mode!r}."
            )

        filtered_results = filter_search_results(
            candidate_results,
            min_results=final_top_k,
        )

        num_filtered = len(candidate_results) - len(filtered_results)
        if num_filtered > 0:
            print(f"[INFO] Filtered noisy chunks: {num_filtered}")

        if use_reranker:
            if self.reranker is None:
                raise ValueError("use_reranker=True, but reranker is not initialized.")

            return self.reranker.rerank(
                query=query,
                results=filtered_results,
                top_k=final_top_k,
            )

        fallback_results = []

        for result in filtered_results:
            if retrieval_mode == "hybrid":
                # RRF values are intentionally small. Scale them into the same
                # confidence range used by the abstention guardrail.
                base_score = min(
                    max(float(result.get("rrf_score", 0.0)) * 30.0, 0.0),
                    1.0,
                )
            else:
                base_score = min(max(float(result.get("score", 0.0)), 0.0), 1.0)

            fallback_results.append(
                {
                    **result,
                    "retrieval_mode": retrieval_mode,
                    "reranker_score": None,
                    "final_score": adjust_score(base_score, result),
                }
            )

        fallback_results.sort(
            key=lambda item: (
                item.get("trusted") is True,
                item["final_score"],
            ),
            reverse=True,
        )

        for rank, result in enumerate(fallback_results[:final_top_k], start=1):
            result["rank"] = rank

        return fallback_results[:final_top_k]

    @staticmethod
    def load(
        bm25_index_path: str | Path,
        faiss_index_dir: str | Path,
        rrf_k: int = 60,
        use_reranker: bool = True,
        reranker_model_name: str = "BAAI/bge-reranker-base",
    ) -> "HybridRetriever":
        bm25_retriever = BM25Retriever.load(bm25_index_path)
        dense_retriever = DenseRetriever.load(faiss_index_dir)

        reranker = None
        if use_reranker:
            reranker = Reranker(model_name=reranker_model_name)

        return HybridRetriever(
            bm25_retriever=bm25_retriever,
            dense_retriever=dense_retriever,
            rrf_k=rrf_k,
            reranker=reranker,
        )
