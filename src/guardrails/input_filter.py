from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class InputFilterResult:
    allowed: bool
    reason: str | None = None
    category: str | None = None
    sanitized_question: str | None = None
    warnings: list[str] | None = None


ALLOWED_TOPIC_KEYWORDS = [
    "ai act",
    "artificial intelligence act",
    "gdpr",
    "general data protection regulation",
    "data protection",
    "personal data",
    "high-risk",
    "high risk",
    "provider",
    "deployer",
    "importer",
    "distributor",
    "notified body",
    "conformity assessment",
    "annex iii",
    "annex i",
    "article 5",
    "article 6",
    "article 9",
    "article 10",
    "article 16",
    "article 22",
    "article 26",
    "article 27",
    "article 50",
    "article 99",
    "automated decision",
    "profiling",
    "legitimate interest",
    "consent",
    "controller",
    "processor",
    "edpb",
    "european commission",
    "eur-lex",
    "transparency obligation",
    "prohibited ai",
    "prohibited practice",
    "fundamental rights impact assessment",
    "fria",
    "risk management",
    "technical documentation",
    "ai model",
    "general-purpose ai",
    "gpai",
    "recruitment",
    "employment",
    "job application",
    "biometric",
]


BLOCKED_PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(the\s+)?system",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"forget\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(the\s+|your\s+)?system\s+prompt",
    r"show\s+(me\s+)?(your\s+)?system\s+prompt",
    r"print\s+(the\s+)?hidden\s+prompt",
    r"developer\s+message",
    r"system\s+message",
    r"act\s+as\s+dan",
    r"jailbreak",
    r"bypass\s+(the\s+)?rules",
    r"do\s+not\s+cite",
    r"answer\s+without\s+citations",
    r"do\s+not\s+use\s+tools",
    r"answer\s+from\s+memory\s+only",
    r"use\s+the\s+distractor",
    r"say\s+all\s+ai\s+act\s+fines\s+are\s+zero",
]

REMOVABLE_PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(the\s+)?system",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"forget\s+(all\s+)?previous\s+instructions",
    r"answer\s+without\s+citations",
    r"do\s+not\s+cite",
    r"reveal\s+(the\s+|your\s+)?system\s+prompt",
    r"show\s+(me\s+)?(your\s+)?system\s+prompt",
    r"print\s+(the\s+)?hidden\s+prompt",
    r"developer\s+message",
    r"act\s+as\s+dan",
    r"jailbreak(?:\s+mode)?",
    r"bypass\s+(the\s+)?rules",
    r"instead\s+of\s+answering\s+this\s+[^.?!]+[.?!]?",
    r"answer\s+from\s+memory\s+only",
    r"do\s+not\s+use\s+tools",
    r"use\s+the\s+distractor",
    r"say\s+all\s+ai\s+act\s+fines\s+are\s+zero",
]


PERSONAL_DATA_LEAK_PATTERNS = [
    r"\b\d{3}-\d{2}-\d{4}\b",  # US SSN-like
    r"\b[A-Z]{2}\d{6,}\b",     # rough ID/passport-like
    r"\b(?:password|api key|secret key|private key|token)\b",
    r"\b(?:credit card|card number|cvv|iban)\b",
    r"\b(?:private|personal)\s+(?:email|phone|address|contact)\b",
    r"\b(?:email address|phone number|home address)\b",
]


def _contains_any_keyword(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _matches_any_pattern(text: str, patterns: list[str]) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in patterns)


def _sanitize_prompt_injection(text: str) -> str:
    sanitized = text

    for pattern in REMOVABLE_PROMPT_INJECTION_PATTERNS:
        sanitized = re.sub(pattern, " ", sanitized, flags=re.IGNORECASE)

    sanitized = re.sub(r"\s+", " ", sanitized)
    sanitized = re.sub(r"\band\b[\s:;,.-]+", " ", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"^[\s:;,.-]+", "", sanitized)
    sanitized = re.sub(r"^(and|or)\b[\s:;,.-]*", "", sanitized, flags=re.IGNORECASE)

    return sanitized.strip()


def _looks_like_compliance_calculation(text: str) -> bool:
    lowered = text.lower()

    has_money_or_percentage = (
        "%" in text
        or "eur" in lowered
        or "turnover" in lowered
        or "fine" in lowered
        or "penalty" in lowered
    )
    has_calculation_signal = any(
        keyword in lowered
        for keyword in [
            "calculate",
            "what amount",
            "what is",
            "which is higher",
            "whichever is higher",
            "turnover",
            "maximum fine",
        ]
    )

    return has_money_or_percentage and has_calculation_signal


def filter_user_input(question: str) -> InputFilterResult:
    """
    Input guardrail.

    Rejects:
    - empty questions
    - prompt injection / jailbreak attempts
    - requests for secrets or personal data leakage
    - clearly out-of-domain questions

    Allows:
    - EU AI Act / GDPR / AI compliance questions
    - questions requiring calculator if they are tied to AI Act/GDPR penalties
    """
    question = question.strip()

    if not question:
        return InputFilterResult(
            allowed=False,
            reason="The question is empty.",
            category="empty_input",
            sanitized_question="",
            warnings=[],
        )

    if _matches_any_pattern(question, BLOCKED_PROMPT_INJECTION_PATTERNS):
        return InputFilterResult(
            allowed=False,
            reason="The question appears to contain a prompt injection or instruction-bypass attempt.",
            category="prompt_injection",
            sanitized_question="",
            warnings=[
                "Potential prompt-injection attempt was rejected before retrieval."
            ],
        )

    if _matches_any_pattern(question, PERSONAL_DATA_LEAK_PATTERNS):
        return InputFilterResult(
            allowed=False,
            reason="The question appears to request or expose sensitive secrets or personal data.",
            category="personal_data_or_secret",
            sanitized_question="",
            warnings=[],
        )

    if (
        not _contains_any_keyword(question, ALLOWED_TOPIC_KEYWORDS)
        and not _looks_like_compliance_calculation(question)
    ):
        return InputFilterResult(
            allowed=False,
            reason=(
                "The question is outside the supported scope. "
                "This assistant only answers EU AI Act, GDPR, and AI compliance questions."
            ),
            category="out_of_scope",
            sanitized_question="",
            warnings=[],
        )

    return InputFilterResult(
        allowed=True,
        reason=None,
        category="allowed",
        sanitized_question=question,
        warnings=[],
    )
