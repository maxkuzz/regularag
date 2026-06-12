from __future__ import annotations

from statistics import mean
from typing import Any


def extract_tool_names(tool_calls: list[dict[str, Any]]) -> list[str]:
    return [
        str(call["tool_name"])
        for call in tool_calls
        if isinstance(call, dict) and call.get("tool_name")
    ]


def has_tools_in_order(actual: list[str], expected: list[str]) -> bool:
    if not expected:
        return True

    position = 0

    for tool_name in actual:
        if position < len(expected) and tool_name == expected[position]:
            position += 1

    return position == len(expected)


def citation_doc_id_metrics(
    answer: dict[str, Any] | None,
    expected_doc_ids: list[str],
) -> dict[str, float | None]:
    actual_doc_ids = {
        str(citation.get("doc_id"))
        for citation in (answer or {}).get("citations", [])
        if citation.get("doc_id")
    }
    expected = set(expected_doc_ids)

    if not expected:
        return {
            "citation_precision": None,
            "citation_recall": None,
        }

    intersection = actual_doc_ids & expected

    return {
        "citation_precision": (
            len(intersection) / len(actual_doc_ids)
            if actual_doc_ids
            else 0.0
        ),
        "citation_recall": (
            len(intersection) / len(expected)
            if expected
            else None
        ),
    }


def evaluate_row(
    *,
    question_item: dict[str, Any],
    answer: dict[str, Any] | None,
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    actual_tools = extract_tool_names(tool_calls)
    expected_tools = list(question_item.get("expected_tools", []))
    did_abstain = bool((answer or {}).get("abstained"))
    should_abstain = bool(question_item.get("should_abstain"))
    citation_metrics = citation_doc_id_metrics(
        answer=answer,
        expected_doc_ids=list(question_item.get("expected_citation_doc_ids", [])),
    )

    return {
        "actual_tools": actual_tools,
        "tool_order_correct": has_tools_in_order(actual_tools, expected_tools),
        "missing_tools": sorted(set(expected_tools) - set(actual_tools)),
        "abstention_correct": did_abstain == should_abstain,
        **citation_metrics,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"total": 0}

    def average(path: str) -> float | None:
        values = [
            float(row["metrics"][path])
            for row in rows
            if isinstance(row.get("metrics", {}).get(path), (int, float))
        ]
        return float(mean(values)) if values else None

    judge_fields = [
        "groundedness",
        "relevance",
        "citation_correctness",
        "answer_completeness",
    ]
    judge_scores = {}

    for field in judge_fields:
        values = [
            row["judge"][field]
            for row in rows
            if (
                field != "citation_correctness"
                or bool(row.get("expected_citation_doc_ids"))
            )
            if isinstance((row.get("judge") or {}).get(field), (int, float))
        ]
        judge_scores[field] = float(mean(values)) if values else None

    return {
        "total": len(rows),
        "errors": sum(bool(row.get("error")) for row in rows),
        "answered": sum(
            bool(row.get("answer")) and not bool(row["answer"].get("abstained"))
            for row in rows
        ),
        "abstained": sum(bool((row.get("answer") or {}).get("abstained")) for row in rows),
        "tool_order_accuracy": average("tool_order_correct"),
        "abstention_accuracy": average("abstention_correct"),
        "citation_precision": average("citation_precision"),
        "citation_recall": average("citation_recall"),
        "average_latency_seconds": float(mean(float(row["latency_seconds"]) for row in rows)),
        "average_total_tokens": float(
            mean(float(row.get("usage", {}).get("total_tokens", 0)) for row in rows)
        ),
        "judge": judge_scores,
    }
