from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.guardrails.data_leakage import contains_sensitive_text
from src.schemas.answer import RAGAnswer


@dataclass
class OutputFilterResult:
    passed: bool
    errors: list[str]


def _find_chunk_by_id(
    chunks: list[dict[str, Any]],
    chunk_id: str,
) -> dict[str, Any] | None:
    for chunk in chunks:
        if chunk.get("chunk_id") == chunk_id:
            return chunk

    return None


def validate_answer_output(
    answer: RAGAnswer,
    retrieved_chunks: list[dict[str, Any]],
    require_citations: bool = True,
    require_trusted_citation: bool = False,
) -> OutputFilterResult:
    """
    Output guardrail.

    Checks:
    - non-abstained answers must have citations
    - cited chunks must exist in retrieved chunks
    - cited doc_id must match chunk doc_id
    - quote must not be empty
    - optionally require at least one trusted citation
    """
    errors: list[str] = []

    if answer.abstained:
        if answer.citations:
            errors.append("Abstained answer should not contain citations.")
        return OutputFilterResult(passed=len(errors) == 0, errors=errors)

    if contains_sensitive_text(answer.answer):
        errors.append("Answer contains a sensitive value and must not be returned.")

    if require_citations and not answer.citations:
        errors.append("Non-abstained answer has no citations.")

    has_trusted_citation = False

    for citation in answer.citations:
        if not citation.doc_id.strip():
            errors.append("Citation has empty doc_id.")

        if not citation.chunk_id.strip():
            errors.append("Citation has empty chunk_id.")

        if not citation.quote.strip():
            errors.append(f"Citation quote is empty for chunk_id={citation.chunk_id}.")

        if contains_sensitive_text(citation.quote):
            errors.append(
                f"Citation quote contains a sensitive value for chunk_id={citation.chunk_id}."
            )

        chunk = _find_chunk_by_id(retrieved_chunks, citation.chunk_id)

        if chunk is None:
            errors.append(f"Citation references unknown chunk_id={citation.chunk_id}.")
            continue

        if citation.doc_id != chunk.get("doc_id"):
            errors.append(
                f"Citation doc_id mismatch for chunk_id={citation.chunk_id}: "
                f"citation doc_id={citation.doc_id}, actual doc_id={chunk.get('doc_id')}."
            )

        if chunk.get("trusted") is True:
            has_trusted_citation = True

    if require_trusted_citation and not has_trusted_citation:
        errors.append("No citation points to a trusted source.")

    return OutputFilterResult(
        passed=len(errors) == 0,
        errors=errors,
    )
