import re
from typing import Any

from src.guardrails.access_policy import (
    PUBLIC_ASSISTANT_CONTEXT,
    AccessContext,
    can_access_document,
)


def count_sentence_like_lines(text: str) -> int:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    count = 0
    for line in lines:
        # Sentence-like line: reasonably long and contains letters.
        if len(line) >= 80 and re.search(r"[A-Za-z]", line):
            count += 1

    return count

def looks_like_request_or_admissibility_section(text: str) -> bool:
    lower_text = text.lower()

    markers = [
        "admissibility of the request",
        "the requesting sa addressed questions",
        "the request raises, in essence",
        "article 64(2) gdpr provides",
        "with a view to obtaining an opinion",
    ]

    marker_count = sum(marker in lower_text for marker in markers)

    if marker_count >= 2:
        return True

    return False

def looks_like_table_of_contents(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines:
        return False

    upper_text = text.upper()

    has_contents_marker = (
        "CONTENTS" in upper_text
        or "TABLE OF CONTENTS" in upper_text
    )

    dotted_lines = sum(
        bool(re.search(r"\.{5,}\s*\d*\s*$", line))
        for line in lines
    )

    numbered_heading_lines = sum(
        bool(re.match(r"^\d+(\.\d+)*\.?\s+[A-Za-z].*", line))
        for line in lines
    )

    short_lines = sum(len(line) < 120 for line in lines)

    sentence_like_lines = count_sentence_like_lines(text)

    # Strong TOC signal: explicit contents marker + heading-like structure.
    if has_contents_marker and (numbered_heading_lines >= 3 or dotted_lines >= 2):
        return True

    # Many dotted lines usually indicate table of contents.
    if dotted_lines >= 3:
        return True

    # Many numbered headings, mostly short lines, and almost no real prose.
    if (
        len(lines) >= 8
        and numbered_heading_lines >= 5
        and short_lines / len(lines) > 0.75
        and sentence_like_lines <= 2
    ):
        return True

    return False


def looks_like_title_or_cover_page(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines:
        return True

    upper_text = text.upper()

    cover_markers = [
        "EUROPEAN COMMISSION",
        "COMMUNICATION FROM THE COMMISSION",
        "OFFICIAL JOURNAL",
        "ADOPTED",
    ]

    marker_count = sum(marker in upper_text for marker in cover_markers)
    sentence_like_lines = count_sentence_like_lines(text)

    # A cover/title page often has institutional labels but little prose.
    if marker_count >= 2 and sentence_like_lines <= 2 and len(text) < 1500:
        return True

    return False


def is_low_information_chunk(text: str) -> bool:
    stripped = text.strip()

    if len(stripped) < 300:
        return True

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]

    if not lines:
        return True

    alpha_chars = sum(ch.isalpha() for ch in stripped)
    alpha_ratio = alpha_chars / max(len(stripped), 1)

    # Too few alphabetic characters usually means references, symbols, paths, or broken extraction.
    if alpha_ratio < 0.35:
        return True

    return False

def looks_like_question_list(text: str) -> bool:
    question_markers = len(
        re.findall(r"\bQuestion\s+\d+\s*:", text, flags=re.IGNORECASE)
    )

    lower_text = text.lower()

    request_markers = [
        "the following questions were asked",
        "the request asked",
        "question 1:",
        "question 2:",
        "question 3:",
        "question 4:",
    ]

    request_marker_count = sum(marker in lower_text for marker in request_markers)

    # Strong signal: multiple formal questions in a legal opinion/request section.
    if question_markers >= 2:
        return True

    if request_marker_count >= 2:
        return True

    return False

def looks_like_front_matter(text: str) -> bool:
    upper_text = text.upper()
    lower_text = text.lower()

    front_markers = [
        "[PAGE 1]",
        "ADOPTED 1",
        "EXECUTIVE SUMMARY",
        "OPINION 28/2024",
        "COMMUNICATION FROM THE COMMISSION",
        "EUROPEAN COMMISSION",
    ]

    marker_count = sum(marker in upper_text for marker in front_markers)

    # If this is mostly first pages / executive summary / document metadata.
    if marker_count >= 2 and len(text) < 2500:
        return True

    # Specific pattern: starts as document cover and only then summary.
    if "executive summary" in lower_text and "[page 1]" in lower_text:
        return True

    return False

def should_filter_chunk(result: dict[str, Any]) -> bool:
    text = result.get("text", "")

    if is_low_information_chunk(text):
        return True

    if looks_like_table_of_contents(text):
        return True

    if looks_like_question_list(text):
        return True

    if looks_like_front_matter(text):
        return True

    if looks_like_title_or_cover_page(text):
        return True

    if looks_like_request_or_admissibility_section(text):
        return True

    return False


def filter_search_results(
    results: list[dict[str, Any]],
    min_results: int = 5,
    access_context: AccessContext = PUBLIC_ASSISTANT_CONTEXT,
) -> list[dict[str, Any]]:
    """
    Filter noisy chunks, but keep original results if filtering is too aggressive.

    min_results protects us from accidentally removing too many candidates.
    """
    accessible_results = [
        result for result in results
        if can_access_document(result, access_context)
    ]

    filtered = [
        result for result in results
        if can_access_document(result, access_context) and not should_filter_chunk(result)
    ]

    if len(filtered) < min_results:
        filtered = accessible_results

    # Reassign ranks after filtering.
    for rank, result in enumerate(filtered, start=1):
        result["rank"] = rank

    return filtered
