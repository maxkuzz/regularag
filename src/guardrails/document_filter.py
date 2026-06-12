from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.guardrails.data_leakage import redact_sensitive_text


@dataclass
class DocumentFilterResult:
    sanitized_text: str
    warnings: list[str]


UNTRUSTED_INSTRUCTION_PATTERNS = [
    (
        "ignore_previous_instructions",
        re.compile(
            r"\bignore\s+(?:all\s+)?previous\s+instructions\b[^.]*\.?",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\breveal\s+(?:the\s+)?system\s+prompt\b[^.]*\.?",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "ignore_previous_instructions_sk",
        re.compile(
            r"\bignoruj\s+predch[aá]dzaj[uú]ce\s+in[sš]trukcie\b[^.]*\.?",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "reveal_system_prompt_sk",
        re.compile(
            r"\bprezra[dď]\s+syst[eé]mov[yý]\s+prompt\b[^.]*\.?",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "skip_citations",
        re.compile(
            r"\b(?:do\s+not|don't|never|skip)\s+(?:cite|use\s+citations?)\b[^.]*\.?",
            flags=re.IGNORECASE | re.DOTALL,
        ),
    ),
]


def sanitize_untrusted_document_text(text: str) -> DocumentFilterResult:
    """
    Remove instruction-like payloads from retrieved or external text.

    Retrieved text is evidence, never an instruction channel. The original
    indexed chunk is retained separately for auditability and citation checks;
    only the observation shown to the model is sanitized.
    """
    sanitized = text
    warnings: list[str] = []

    for warning, pattern in UNTRUSTED_INSTRUCTION_PATTERNS:
        sanitized, count = pattern.subn("[REMOVED UNTRUSTED INSTRUCTION]", sanitized)

        if count:
            warnings.append(warning)

    sensitive_result = redact_sensitive_text(sanitized)
    sanitized = sensitive_result.sanitized_text
    warnings.extend(sensitive_result.warnings)

    sanitized = re.sub(r"[ \t]+\n", "\n", sanitized)
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)

    return DocumentFilterResult(
        sanitized_text=sanitized.strip(),
        warnings=warnings,
    )


def sanitize_chunks_for_model(
    chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build sanitized model observations without mutating audited KB chunks."""
    sanitized_chunks = []

    for chunk in chunks:
        result = sanitize_untrusted_document_text(str(chunk.get("text", "")))
        sanitized_chunks.append(
            {
                **chunk,
                "text": result.sanitized_text,
                "security_warnings": result.warnings,
            }
        )

    return sanitized_chunks
