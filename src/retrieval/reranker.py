from typing import Any

from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


def adjust_score(score: float, result: dict[str, Any]) -> float:
    """
    Add a provenance prior without looking at evaluation-only labels.

    `status=distractor` and `status=near_duplicate` are ground-truth labels used
    by robustness tests. Ranking on those labels would leak the answer into the
    retriever. The production signal is whether a source is trusted.
    """
    adjusted = float(score)
    trusted = result.get("trusted", False)

    if trusted is True:
        adjusted += 0.10
    else:
        adjusted -= 0.15

    return adjusted


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL):
        self.model_name = model_name
        self.model = CrossEncoder(model_name)


    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not results:
            return []

        pairs = [(query, result["text"]) for result in results]

        scores = self.model.predict(pairs)

        reranked_results = []

        for result, score in zip(results, scores):
            raw_score = float(score)
            final_score = adjust_score(raw_score, result)

            updated_result = {
                **result,
                "reranker_score": raw_score,
                "final_score": final_score,
                "pre_rerank_rank": result.get("rank"),
                "pre_rerank_rrf_score": result.get("rrf_score"),
            }
            reranked_results.append(updated_result)

        reranked_results.sort(
            key=lambda item: (
                item.get("trusted") is True,
                item["final_score"],
            ),
            reverse=True,
        )

        for rank, result in enumerate(reranked_results[:top_k], start=1):
            result["rank"] = rank

        return reranked_results[:top_k]
