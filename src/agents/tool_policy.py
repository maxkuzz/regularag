from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


LEGAL_KEYWORDS = [
    "ai act",
    "artificial intelligence act",
    "gdpr",
    "general data protection regulation",
    "article ",
    "annex ",
    "edpb",
    "european data protection board",
    "compliance",
    "penalty",
    "penalties",
    "fine",
    "fines",
    "high-risk",
    "high risk",
    "prohibited",
    "provider",
    "deployer",
    "personal data",
    "legitimate interest",
]

EXTERNAL_BACKGROUND_SUBJECTS = {
    "eur-lex": "EUR-Lex",
    "european commission": "European Commission",
    "general data protection regulation": "General Data Protection Regulation",
    "artificial intelligence act": "Artificial Intelligence Act",
}

BACKGROUND_REQUEST_PATTERNS = [
    r"\bbriefly\s+identify\b",
    r"\bshort\s+background\b",
    r"\bgive\s+only\s+a\s+(brief|short)\b",
    r"\bwhat\s+is\b",
    r"\boverview\b",
]

LEGAL_FOLLOW_UP_PATTERNS = [
    r"\brelated\s+to\s+gdpr\b",
    r"\bunder\s+(the\s+)?(ai act|gdpr)\b",
    r"\blegal\s+sources?\b",
    r"\bcompliance\b",
    r"\bobligations?\b",
    r"\bpenalt(y|ies)\b",
    r"\bfines?\b",
    r"\barticle\s+\d+\b",
]


@dataclass
class ToolPlan:
    required_tools: list[str] = field(default_factory=list)
    external_query: str | None = None
    requires_legal_grounding: bool = False
    requires_calculation: bool = False
    notes: list[str] = field(default_factory=list)


def _contains_any(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _find_external_subject(question: str) -> str | None:
    lowered = question.lower()

    for marker, subject in EXTERNAL_BACKGROUND_SUBJECTS.items():
        if marker in lowered:
            return subject

    return None


def _looks_like_calculation(question: str) -> bool:
    lowered = question.lower()
    has_numeric_signal = bool(re.search(r"\d", question))
    has_calculation_signal = any(
        marker in lowered
        for marker in [
            "%",
            "turnover",
            "calculate",
            "what amount",
            "which is higher",
            "whichever is higher",
            "maximum fine",
        ]
    )

    return has_numeric_signal and has_calculation_signal


def _is_pure_calculation(question: str) -> bool:
    lowered = question.lower()

    if not _looks_like_calculation(question):
        return False

    if "what is" in lowered and "%" in question:
        return "compare the ai act" not in lowered

    if (
        "which is higher" in lowered
        or "what amount is higher" in lowered
    ) and not _contains_any(
        question,
        ["ai act", "gdpr", "article ", "annex "],
    ):
        return True

    return False


def build_tool_plan(question: str) -> ToolPlan:
    """
    Build a small deterministic tool policy for the single-agent ReAct loop.

    The model may still request additional tools, but these minimum steps are
    executed in a stable order before a final answer can be accepted.
    """
    external_query = _find_external_subject(question)
    asks_for_background = external_query is not None and _matches_any(
        question,
        BACKGROUND_REQUEST_PATTERNS,
    )
    has_legal_follow_up = _matches_any(question, LEGAL_FOLLOW_UP_PATTERNS)
    requires_calculation = _looks_like_calculation(question)
    requires_legal_grounding = (
        (
            _contains_any(question, LEGAL_KEYWORDS)
            or (asks_for_background and has_legal_follow_up)
        )
        and not _is_pure_calculation(question)
        and not (asks_for_background and not has_legal_follow_up)
    )

    required_tools: list[str] = []
    notes: list[str] = []

    if asks_for_background:
        required_tools.append("wikipedia_summary")
        notes.append("External background information is useful for this question.")

    if requires_legal_grounding:
        required_tools.append("search_kb")
        notes.append("Legal or compliance claims require local knowledge-base evidence.")

    if requires_calculation:
        required_tools.append("calculator")
        notes.append("The question contains arithmetic that must be delegated to calculator.")

    return ToolPlan(
        required_tools=required_tools,
        external_query=external_query,
        requires_legal_grounding=requires_legal_grounding,
        requires_calculation=requires_calculation,
        notes=notes,
    )


def build_calculator_expression(
    question: str,
    search_results: list[dict[str, Any]] | None = None,
) -> str | None:
    """
    Build the common percentage-of-turnover expression used by the benchmark.

    If the question does not contain an explicit percentage, retrieve it from
    legal evidence for the two supported AI Act penalty tiers.
    """
    percentages = re.findall(r"(\d+(?:[.,]\d+)?)\s*%", question)
    percentage: float | None = None

    if percentages:
        percentage = float(percentages[0].replace(",", "."))

    lowered = question.lower()

    if percentage is None and "prohibited" in lowered:
        percentage = 7.0
    elif percentage is None and (
        "general-purpose" in lowered
        or "general purpose" in lowered
        or "other than article 5" in lowered
    ):
        percentage = 3.0

    if percentage is None and search_results:
        evidence_text = "\n".join(
            str(result.get("text", ""))
            for result in search_results
        )
        evidence_percentages = re.findall(r"(\d+(?:[.,]\d+)?)\s*%", evidence_text)

        if evidence_percentages:
            percentage = float(evidence_percentages[0].replace(",", "."))

    if percentage is None:
        return None

    amounts = []
    for raw_amount in re.findall(r"\d[\d,\s]*(?:\.\d+)?", question):
        normalized = raw_amount.replace(",", "").replace(" ", "")

        try:
            amounts.append(float(normalized))
        except ValueError:
            continue

    turnover_candidates = [
        amount
        for amount in amounts
        if amount >= 1000 and amount != percentage
    ]

    if not turnover_candidates:
        return None

    turnover = max(turnover_candidates)
    return f"{turnover:g} * {percentage / 100:g}"


def build_planned_arguments(
    tool_name: str,
    question: str,
    plan: ToolPlan,
    search_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if tool_name == "wikipedia_summary":
        return {
            "query": plan.external_query or question,
            "language": "en",
        }

    if tool_name == "search_kb":
        return {
            "query": question,
            "top_k": 5,
        }

    if tool_name == "calculator":
        expression = build_calculator_expression(
            question=question,
            search_results=search_results,
        )
        return {"expr": expression or ""}

    return {}
