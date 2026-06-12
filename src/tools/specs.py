from __future__ import annotations

from typing import Any


OLLAMA_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": (
                "Search the curated EU AI Act and GDPR knowledge base. "
                "Use it for legal and compliance claims."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a simple arithmetic expression safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string"},
                },
                "required": ["expr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wikipedia_summary",
            "description": (
                "Fetch short external background information from Wikipedia. "
                "Do not treat this as legal authority."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "language": {
                        "type": "string",
                        "enum": ["en"],
                        "default": "en",
                    },
                },
                "required": ["query"],
            },
        },
    },
]
