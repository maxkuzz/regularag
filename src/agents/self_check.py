from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from src.llm.model_config import ModelConfig
from src.llm.json_output import parse_json_output
from src.llm.ollama_client import (
    OllamaClientError,
    ollama_chat_json,
    ollama_chat_text,
)
from src.prompts.self_check_prompts import (
    SELF_CHECK_SYSTEM_PROMPT,
    build_self_check_prompt,
)
from src.schemas.answer import RAGAnswer
from src.schemas.self_check import SelfCheckResult


class SelfCheckError(RuntimeError):
    pass


def _is_wikipedia_only_background(
    answer: RAGAnswer,
    retrieved_chunks: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
) -> bool:
    wikipedia_observations = [
        observation
        for observation in tool_observations
        if observation.get("tool") == "wikipedia_summary"
        and observation.get("summary")
        and not observation.get("error")
    ]

    if retrieved_chunks or not wikipedia_observations or answer.citations:
        return False

    answer_lower = answer.answer.lower()
    return any(
        str(observation.get("title", "")).lower() in answer_lower
        for observation in wikipedia_observations
        if observation.get("title")
    )


def run_self_check(
    question: str,
    answer: RAGAnswer,
    retrieved_chunks: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]] | None = None,
    config: ModelConfig | None = None,
    debug: bool = False,
    force_llm: bool = False,
) -> SelfCheckResult:
    """
    LLM-based self-check.

    It verifies whether the answer is supported by the retrieved chunks.
    The result is validated with Pydantic.
    """
    messages = [
        {
            "role": "system",
            "content": SELF_CHECK_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": build_self_check_prompt(
                question=question,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                tool_observations=tool_observations,
            ),
        },
    ]
    observations = tool_observations or []

    if (
        not force_llm
        and _is_wikipedia_only_background(answer, retrieved_chunks, observations)
    ):
        return SelfCheckResult(
            supported=True,
            unsupported_claims=[],
            missing_citations=[],
            notes="Short background answer is supported by the Wikipedia observation.",
        )

    try:
        raw_content = ollama_chat_json(
            messages=messages,
            config=config,
            debug=debug,
        )

        if not raw_content.strip():
            raw_content = ollama_chat_text(
                messages=messages,
                config=config,
                debug=debug,
            )
    except OllamaClientError as exc:
        raise SelfCheckError(f"LLM unavailable during self-check: {exc}") from exc

    if debug:
        print()
        print("=" * 100)
        print("RAW SELF-CHECK OUTPUT:")
        print(raw_content)

    try:
        parsed = parse_json_output(raw_content)
    except json.JSONDecodeError as exc:
        raise SelfCheckError(
            f"Self-check did not return valid JSON: {exc}. Raw output: {raw_content}"
        ) from exc

    try:
        return SelfCheckResult.model_validate(parsed)
    except ValidationError as exc:
        raise SelfCheckError(
            f"Self-check output did not match schema: {exc}. Raw output: {raw_content}"
        ) from exc
