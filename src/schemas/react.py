from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    tool_name: Literal["search_kb", "calculator", "wikipedia_summary"]
    arguments: dict[str, Any] = Field(default_factory=dict)


class ReActStep(BaseModel):
    step_type: Literal["tool_call", "final_answer"]
    thought: str = Field(
        ...,
        description="Short high-level reasoning summary, not hidden chain-of-thought.",
    )
    tool_call: ToolCall | None = None
    final_answer: dict[str, Any] | None = None