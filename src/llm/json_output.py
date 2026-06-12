from __future__ import annotations

import json
import re
from typing import Any


def strip_json_markdown_fence(text: str) -> str:
    text = text.strip()

    if not text.startswith("```"):
        return text

    lines = text.splitlines()

    if lines and lines[0].startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def parse_json_output(text: str) -> Any:
    # Some hosted models emit literal line breaks inside JSON string values.
    # strict=False accepts those control characters while preserving JSON
    # structure validation.
    clean_text = strip_json_markdown_fence(text)
    clean_text = re.sub(
        r"(?m)^(\s*)\*{2}(?=\"[^\"\r\n]+\"\s*:)",
        r"\1",
        clean_text,
    )
    return json.loads(clean_text, strict=False)
