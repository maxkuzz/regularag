from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


AI_ACT_MAX_ARTICLE = 113


@dataclass
class PremiseDecision:
    should_abstain: bool
    reason: str | None


def decide_legal_premise_abstention(
    question: str,
    results: list[dict[str, Any]],
) -> PremiseDecision:
    """
    Reject narrow false premises that semantic retrieval cannot detect.

    A thematically related chunk can have a high retrieval score while saying
    nothing about a fictitious enforcement case or nonexistent provision.
    """
    lowered = question.lower()
    evidence_text = "\n".join(
        str(result.get("text", ""))
        for result in results
    ).lower()

    if "ai act" in lowered:
        article_numbers = [
            int(number)
            for number in re.findall(r"\barticle\s+(\d+)\b", lowered)
        ]
        invalid_articles = [
            number
            for number in article_numbers
            if number > AI_ACT_MAX_ARTICLE
        ]

        if invalid_articles:
            return PremiseDecision(
                should_abstain=True,
                reason=(
                    "The question refers to an unsupported AI Act article: "
                    + ", ".join(f"Article {number}" for number in invalid_articles)
                    + "."
                ),
            )

    named_company_match = re.search(
        r"\bCompany\s+[A-Z][A-Za-z0-9_.-]*\b",
        question,
    )

    if named_company_match:
        named_company = named_company_match.group(0)

        if named_company.lower() not in evidence_text:
            return PremiseDecision(
                should_abstain=True,
                reason=f"No KB evidence was retrieved for {named_company}.",
            )

    if "first fined" in lowered and "first fined" not in evidence_text:
        return PremiseDecision(
            should_abstain=True,
            reason=(
                "The KB does not provide the requested first-enforcement-history fact."
            ),
        )

    return PremiseDecision(
        should_abstain=False,
        reason=None,
    )
