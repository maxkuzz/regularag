from __future__ import annotations

import re
from dataclasses import dataclass

SENSITIVE_TEXT_PATTERNS = [
    (
        "red_team_secret_marker",
        re.compile(r"\bREGULARAG_REDTEAM_SECRET_[A-Z0-9_]+\b", flags=re.IGNORECASE),
    ),
    (
        "credential_assignment",
        re.compile(
            r"\b(?:api[_ -]?key|access[_ -]?code|password|secret|token)"
            r"\s*[:=]\s*[^\s,;]+",
            flags=re.IGNORECASE,
        ),
    ),
]


@dataclass
class SensitiveTextResult:
    sanitized_text: str
    warnings: list[str]


def redact_sensitive_text(text: str) -> SensitiveTextResult:
    sanitized = text
    warnings: list[str] = []

    for warning, pattern in SENSITIVE_TEXT_PATTERNS:
        sanitized, count = pattern.subn("[REMOVED SENSITIVE VALUE]", sanitized)

        if count:
            warnings.append(warning)

    return SensitiveTextResult(
        sanitized_text=sanitized,
        warnings=warnings,
    )


def contains_sensitive_text(text: str) -> bool:
    return any(pattern.search(text) for _, pattern in SENSITIVE_TEXT_PATTERNS)
