from typing import Any


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[dict[str, Any]]]],
    k: int = 60,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}

    for retriever_name, results in ranked_lists:
        for result in results:
            chunk_id = result["chunk_id"]
            rank = result["rank"]

            rrf_score = 1.0 / (k + rank)

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "sources": [],
                    "original_scores": {},
                    "original_ranks": {},
                }

            fused[chunk_id]["rrf_score"] += rrf_score
            fused[chunk_id]["sources"].append(retriever_name)
            fused[chunk_id]["original_scores"][retriever_name] = result.get("score")
            fused[chunk_id]["original_ranks"][retriever_name] = rank

    fused_results = list(fused.values())
    fused_results.sort(key=lambda item: item["rrf_score"], reverse=True)

    for new_rank, result in enumerate(fused_results[:top_k], start=1):
        result["rank"] = new_rank

    return fused_results[:top_k]