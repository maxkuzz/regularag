from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class AbstentionDecision:
    should_abstain: bool
    reason: str | None
    confidence: float


def get_result_score(result: dict[str, Any]) -> float:
    score = result.get("final_score")

    if score is None:
        score = result.get("reranker_score")

    if score is None:
        return 0.0

    return float(score)


def has_trusted_result(results: list[dict[str, Any]]) -> bool:
    return any(result.get("trusted") is True for result in results)


def decide_retrieval_abstention(
    results: list[dict[str, Any]],
    min_top_score: float = 0.25,
    require_trusted_source: bool = False,
) -> AbstentionDecision:
    """
    Decide whether to abstain based on retrieval quality.

    For this project:
    - Low top score means weak retrieval confidence.
    - Optional trusted-source requirement can be enabled for high-stakes legal answers.
    """
    if not results:
        return AbstentionDecision(
            should_abstain=True,
            reason="No relevant chunks were retrieved.",
            confidence=0.0,
        )

    top_score = get_result_score(results[0])

    if top_score < min_top_score:
        return AbstentionDecision(
            should_abstain=True,
            reason=f"Top retrieval score was below threshold: {top_score:.3f}.",
            confidence=top_score,
        )

    if require_trusted_source and not has_trusted_result(results):
        return AbstentionDecision(
            should_abstain=True,
            reason="No trusted source was retrieved.",
            confidence=min(top_score, 0.4),
        )

    return AbstentionDecision(
        should_abstain=False,
        reason=None,
        confidence=min(max(top_score, 0.0), 1.0),
    )