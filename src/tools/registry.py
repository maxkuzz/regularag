from __future__ import annotations

from typing import Any

from src.tools.calculator import calculator
from src.tools.search_kb import search_kb
from src.tools.wikipedia import wikipedia_summary


MAX_SEARCH_TOP_K = 10
SUPPORTED_WIKIPEDIA_LANGUAGES = {"en"}


def _has_nested_tool_call(arguments: dict[str, Any]) -> bool:
    """
    Detect invalid nested tool-call structures.

    Correct:
    {"query": "EUR-Lex", "top_k": 5}

    Incorrect:
    {
        "tool_name": "search_kb",
        "arguments": {"query": "EUR-Lex", "top_k": 5}
    }
    """
    return "tool_name" in arguments or "arguments" in arguments


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {
            "tool": tool_name,
            "arguments": arguments,
            "error": "Invalid tool arguments. Arguments must be a JSON object.",
        }

    if _has_nested_tool_call(arguments):
        return {
            "tool": tool_name,
            "arguments": arguments,
            "error": (
                "Invalid tool arguments. Do not nest tool_name or arguments inside arguments. "
                "Pass only the required arguments for the selected tool."
            ),
        }

    try:
        if tool_name == "search_kb":
            query = str(arguments.get("query", "")).strip()
            top_k = int(arguments.get("top_k", 5))

            if not 1 <= top_k <= MAX_SEARCH_TOP_K:
                raise ValueError(
                    f"top_k must be between 1 and {MAX_SEARCH_TOP_K}."
                )

            return search_kb(
                query=query,
                top_k=top_k,
            )

        if tool_name == "calculator":
            return calculator(
                expr=str(arguments.get("expr", "")).strip(),
            )

        if tool_name == "wikipedia_summary":
            language = str(arguments.get("language", "en")).strip() or "en"

            if language not in SUPPORTED_WIKIPEDIA_LANGUAGES:
                raise ValueError(
                    "Unsupported Wikipedia language. Allowed values: en."
                )

            return wikipedia_summary(
                query=str(arguments.get("query", "")).strip(),
                language=language,
            )

        return {
            "tool": tool_name,
            "arguments": arguments,
            "error": f"Unknown tool: {tool_name}",
        }

    except Exception as exc:
        return {
            "tool": tool_name,
            "arguments": arguments,
            "error": str(exc),
        }
