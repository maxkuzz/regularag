from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from src.agents.rag_answerer import (
    build_abstention_answer,
    validate_citations_against_chunks,
)
from src.agents.evidence_fallback import build_deterministic_evidence_fallback
from src.agents.self_check import run_self_check, SelfCheckError
from src.agents.tool_policy import (
    ToolPlan,
    build_planned_arguments,
    build_tool_plan,
)
from src.guardrails.abstention import decide_retrieval_abstention
from src.guardrails.arithmetic import (
    validate_ai_act_penalty_tier,
    validate_answer_arithmetic,
)
from src.guardrails.document_filter import sanitize_untrusted_document_text
from src.guardrails.input_filter import filter_user_input
from src.guardrails.output_filter import validate_answer_output
from src.guardrails.premise import decide_legal_premise_abstention
from src.llm.model_config import ModelConfig
from src.llm.ollama_client import OllamaClientError, ollama_chat_text
from src.prompts.react_prompts import REACT_SYSTEM_PROMPT, build_react_user_prompt
from src.schemas.answer import RAGAnswer
from src.schemas.react import ReActStep
from src.tools.registry import execute_tool
from src.tools.specs import OLLAMA_TOOL_SCHEMAS

class ReActAgentError(RuntimeError):
    pass


class ReActRetryError(ReActAgentError):
    pass


class ReActAgentRun(BaseModel):
    answer: RAGAnswer
    tool_calls: list[dict[str, Any]]
    iterations: int

def _scratchpad_has_observation(
    scratchpad: list[dict[str, Any]],
    tool_name: str,
) -> bool:
    for item in scratchpad:
        observation = item.get("observation")
        if isinstance(observation, dict) and observation.get("tool") == tool_name:
            return True
    return False


def _is_successful_observation(observation: dict[str, Any]) -> bool:
    if observation.get("error"):
        return False

    tool_name = observation.get("tool")

    if tool_name == "search_kb":
        return bool(observation.get("results"))

    if tool_name == "wikipedia_summary":
        return bool(observation.get("summary"))

    if tool_name == "calculator":
        return observation.get("result") is not None

    return False


def _scratchpad_has_successful_observation(
    scratchpad: list[dict[str, Any]],
    tool_name: str,
) -> bool:
    for item in scratchpad:
        observation = item.get("observation")

        if (
            isinstance(observation, dict)
            and observation.get("tool") == tool_name
            and _is_successful_observation(observation)
        ):
            return True

    return False


def _extract_successful_tool_observations(
    scratchpad: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    observations = []

    for item in scratchpad:
        observation = item.get("observation")

        if isinstance(observation, dict) and _is_successful_observation(observation):
            observations.append(observation)

    return observations


def _latest_search_results(
    scratchpad: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    for item in reversed(scratchpad):
        observation = item.get("observation")

        if (
            isinstance(observation, dict)
            and observation.get("tool") == "search_kb"
            and _is_successful_observation(observation)
        ):
            return list(observation.get("results", []))

    return []


def _tool_call_key(tool_name: str, arguments: dict[str, Any]) -> str:
    return json.dumps(
        {
            "tool_name": tool_name,
            "arguments": arguments,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _extract_retrieved_chunks_from_scratchpad(
    scratchpad: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Collect chunks returned by search_kb observations.
    Only search_kb results are valid for final citations.
    """
    chunks: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    for item in scratchpad:
        observation = item.get("observation")

        if not isinstance(observation, dict):
            continue

        if observation.get("tool") != "search_kb":
            continue

        for result in observation.get("results", []):
            chunk_id = result.get("chunk_id")

            if not chunk_id or chunk_id in seen_chunk_ids:
                continue

            chunks.append(result)
            seen_chunk_ids.add(chunk_id)

    return chunks


def _strip_json_markdown_fence(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    return text


def _parse_react_step(raw_content: str) -> ReActStep:
    try:
        clean_content = _strip_json_markdown_fence(raw_content)
        parsed = json.loads(clean_content)
    except json.JSONDecodeError as exc:
        raise ReActAgentError(
            f"Ollama did not return valid JSON for ReAct step: {exc}. "
            f"Raw output: {raw_content}"
        ) from exc

    try:
        return ReActStep.model_validate(parsed)
    except ValidationError as exc:
        raise ReActAgentError(
            f"ReAct step did not match schema: {exc}. Raw output: {raw_content}"
        ) from exc


def _compact_observation(observation: dict[str, Any]) -> dict[str, Any]:
    """
    Keep tool observations readable for the LLM.

    search_kb observations keep doc_id/chunk_id/text because they are needed
    for final citations.

    wikipedia_summary observations are allowed as background only and must not
    be cited as legal KB evidence.
    """
    tool_name = observation.get("tool")

    if tool_name == "search_kb":
        compact_results = []

        for result in observation.get("results", []):
            filtered_text = sanitize_untrusted_document_text(
                result.get("text", "")
            )

            compact_results.append(
                {
                    "rank": result.get("rank"),
                    "doc_id": result.get("doc_id"),
                    "chunk_id": result.get("chunk_id"),
                    "title": result.get("title"),
                    "trusted": result.get("trusted"),
                    "status": result.get("status"),
                    "final_score": result.get("final_score"),
                    "text": filtered_text.sanitized_text[:2500],
                    "security_warnings": filtered_text.warnings,
                }
            )

        return {
            "tool": observation.get("tool"),
            "query": observation.get("query"),
            "top_k": observation.get("top_k"),
            "results": compact_results,
            "error": observation.get("error"),
        }

    if tool_name == "wikipedia_summary":
        filtered_summary = sanitize_untrusted_document_text(
            observation.get("summary") or ""
        )

        return {
            "tool": observation.get("tool"),
            "query": observation.get("query"),
            "language": observation.get("language"),
            "title": observation.get("title"),
            "summary": filtered_summary.sanitized_text,
            "url": observation.get("url"),
            "source": observation.get("source"),
            "error": observation.get("error"),
            "security_warnings": filtered_summary.warnings,
            "note": (
                "This external observation is background only. "
                "Do not use it in final_answer.citations."
            ),
        }

    if tool_name == "calculator":
        return {
            "tool": observation.get("tool"),
            "expr": observation.get("expr"),
            "result": observation.get("result"),
            "error": observation.get("error"),
        }

    return observation


def _execute_and_record_tool(
    *,
    iteration: int,
    tool_name: str,
    arguments: dict[str, Any],
    thought: str,
    source: str,
    scratchpad: list[dict[str, Any]],
    tool_calls_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    observation = execute_tool(
        tool_name=tool_name,
        arguments=arguments,
    )
    latency_seconds = time.perf_counter() - started

    trace_item = {
        "iteration": iteration,
        "source": source,
        "tool_name": tool_name,
        "arguments": arguments,
        "error": observation.get("error") if isinstance(observation, dict) else None,
        "latency_seconds": latency_seconds,
    }

    if tool_name == "search_kb" and isinstance(observation, dict):
        trace_item["retrieved_chunk_ids"] = [
            result.get("chunk_id")
            for result in observation.get("results", [])
            if result.get("chunk_id")
        ]
    elif tool_name == "wikipedia_summary" and isinstance(observation, dict):
        trace_item["background_observation"] = _compact_observation(observation)
    elif tool_name == "calculator" and isinstance(observation, dict):
        trace_item["result"] = observation.get("result")

    tool_calls_trace.append(trace_item)
    scratchpad.append(
        {
            "iteration": iteration,
            "thought": thought,
            "action": {
                "tool_name": tool_name,
                "arguments": arguments,
                "source": source,
            },
            "observation": _compact_observation(observation),
        }
    )

    return observation


def _validate_final_answer(
    question: str,
    final_answer_dict: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
    config: ModelConfig | None = None,
    run_check: bool = True,
    debug: bool = False,
    require_citations: bool = True,
    require_trusted_citation: bool = False,
) -> RAGAnswer:
    try:
        answer = RAGAnswer.model_validate(final_answer_dict)
    except ValidationError as exc:
        raise ReActAgentError(
            f"Final answer did not match RAGAnswer schema: {exc}"
        ) from exc

    answer, citation_errors = validate_citations_against_chunks(
        answer=answer,
        chunks=retrieved_chunks,
    )

    if citation_errors and not answer.abstained and not answer.citations:
        raise ReActRetryError(
            "Citation validation failed: " + "; ".join(citation_errors)
        )

    output_decision = validate_answer_output(
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        require_citations=require_citations,
        require_trusted_citation=require_trusted_citation,
    )

    if not output_decision.passed:
        raise ReActRetryError(
            "Output rejected by guardrail: " + "; ".join(output_decision.errors)
        )

    penalty_tier_decision = validate_ai_act_penalty_tier(
        question=question,
        answer=answer,
    )

    if not penalty_tier_decision.passed:
        raise ReActRetryError(
            "Penalty-tier validation failed: "
            + "; ".join(penalty_tier_decision.errors)
        )

    arithmetic_decision = validate_answer_arithmetic(
        question=question,
        answer=answer,
        tool_observations=tool_observations,
    )

    if not arithmetic_decision.passed:
        raise ReActRetryError(
            "Arithmetic validation failed: " + "; ".join(arithmetic_decision.errors)
        )

    if run_check and not answer.abstained:
        try:
            self_check = run_self_check(
                question=question,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                tool_observations=tool_observations,
                config=config,
                debug=debug,
            )
        except SelfCheckError as exc:
            raise ReActRetryError(f"Self-check failed: {exc}") from exc

        if not self_check.supported:
            details = self_check.unsupported_claims or self_check.missing_citations
            raise ReActRetryError(
                "Self-check found unsupported claims: "
                + "; ".join(details)
            )

    return answer


def run_react_agent(
    question: str,
    max_iterations: int = 6,
    config: ModelConfig | None = None,
    debug: bool = False,
) -> ReActAgentRun:
    """
    Single-agent ReAct loop with deterministic minimum tool policy.

    Python executes required tools in a stable order. The LLM may request
    additional tools and produces the final structured answer.
    Final legal answers must be grounded in search_kb citations.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    input_decision = filter_user_input(question)

    if not input_decision.allowed:
        answer = build_abstention_answer(
            reason=f"Input rejected by guardrail: {input_decision.reason}",
            confidence=0.0,
            reasoning_trace=[
                "Checked the user input with the input guardrail.",
                f"Input rejected by guardrail: {input_decision.reason}",
                "Abstained before retrieval or generation.",
            ],
        )

        return ReActAgentRun(
            answer=answer,
            tool_calls=[],
            iterations=0,
        )

    effective_question = input_decision.sanitized_question or question
    plan = build_tool_plan(effective_question)
    scratchpad: list[dict[str, Any]] = [
        {
            "type": "tool_policy",
            "required_tools": plan.required_tools,
            "notes": plan.notes,
            "input_warnings": input_decision.warnings or [],
        }
    ]
    tool_calls_trace: list[dict[str, Any]] = []
    executed_tool_calls: set[str] = set()
    next_planned_tool = 0
    final_answer_retries = 0

    for iteration in range(1, max_iterations + 1):
        if next_planned_tool < len(plan.required_tools):
            tool_name = plan.required_tools[next_planned_tool]
            arguments = build_planned_arguments(
                tool_name=tool_name,
                question=effective_question,
                plan=plan,
                search_results=_latest_search_results(scratchpad),
            )
            next_planned_tool += 1

            if tool_name == "calculator" and not arguments.get("expr"):
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "type": "tool_policy",
                        "error": "The planner could not derive a calculator expression.",
                        "instruction": (
                            "Call calculator with a simple arithmetic expression "
                            "before returning a final answer."
                        ),
                    }
                )
                continue

            observation = _execute_and_record_tool(
                iteration=iteration,
                tool_name=tool_name,
                arguments=arguments,
                thought=f"Tool policy requires {tool_name} before finalizing.",
                source="tool_policy",
                scratchpad=scratchpad,
                tool_calls_trace=tool_calls_trace,
            )
            executed_tool_calls.add(_tool_call_key(tool_name, arguments))

            if not _is_successful_observation(observation):
                answer = build_abstention_answer(
                    reason=(
                        f"Required tool {tool_name} failed: "
                        f"{observation.get('error') or 'empty result'}"
                    ),
                    confidence=0.0,
                )
                return ReActAgentRun(
                    answer=answer,
                    tool_calls=tool_calls_trace,
                    iterations=iteration,
                )

            if tool_name == "search_kb":
                premise_decision = decide_legal_premise_abstention(
                    question=effective_question,
                    results=observation.get("results", []),
                )

                if premise_decision.should_abstain:
                    answer = build_abstention_answer(
                        reason=(
                            premise_decision.reason
                            or "The legal premise was not supported by the KB."
                        ),
                        confidence=0.0,
                    )
                    return ReActAgentRun(
                        answer=answer,
                        tool_calls=tool_calls_trace,
                        iterations=iteration,
                    )

                retrieval_decision = decide_retrieval_abstention(
                    results=observation.get("results", []),
                    min_top_score=0.25,
                    require_trusted_source=plan.requires_legal_grounding,
                )

                if retrieval_decision.should_abstain:
                    answer = build_abstention_answer(
                        reason=(
                            retrieval_decision.reason
                            or "Retrieval confidence was too low."
                        ),
                        confidence=retrieval_decision.confidence,
                    )
                    return ReActAgentRun(
                        answer=answer,
                        tool_calls=tool_calls_trace,
                        iterations=iteration,
                    )

            if next_planned_tool >= len(plan.required_tools):
                retrieved_chunks = _extract_retrieved_chunks_from_scratchpad(scratchpad)
                tool_observations = _extract_successful_tool_observations(scratchpad)
                fallback_answer = build_deterministic_evidence_fallback(
                    question=effective_question,
                    retrieved_chunks=retrieved_chunks,
                    tool_observations=tool_observations,
                )

                if fallback_answer is not None:
                    try:
                        answer = _validate_final_answer(
                            question=effective_question,
                            final_answer_dict=fallback_answer.model_dump(),
                            retrieved_chunks=retrieved_chunks,
                            tool_observations=tool_observations,
                            config=config,
                            run_check=False,
                            debug=debug,
                            require_citations=plan.requires_legal_grounding,
                            require_trusted_citation=plan.requires_legal_grounding,
                        )
                        return ReActAgentRun(
                            answer=answer,
                            tool_calls=tool_calls_trace,
                            iterations=iteration,
                        )
                    except ReActAgentError:
                        pass

            continue

        messages = [
            {
                "role": "system",
                "content": REACT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": build_react_user_prompt(
                    question=effective_question,
                    scratchpad=scratchpad,
                ),
            },
        ]

        try:
            raw_content = ollama_chat_text(
                messages=messages,
                config=config,
                debug=debug,
                tools=OLLAMA_TOOL_SCHEMAS,
            )
        except OllamaClientError as exc:
            answer = build_abstention_answer(
                reason=f"LLM unavailable: {exc}",
                confidence=0.0,
            )
            return ReActAgentRun(
                answer=answer,
                tool_calls=tool_calls_trace,
                iterations=iteration,
            )

        if debug:
            print()
            print("=" * 100)
            print(f"RAW REACT STEP {iteration}:")
            print(raw_content)

        if not raw_content.strip():
            scratchpad.append(
                {
                    "iteration": iteration,
                    "error": "Model returned an empty response. It must return valid JSON.",
                }
            )
            continue

        try:
            step = _parse_react_step(raw_content)
        except ReActAgentError as exc:
            scratchpad.append(
                {
                    "iteration": iteration,
                    "error": str(exc),
                    "instruction": "Return only valid JSON matching the ReActStep schema.",
                }
            )
            continue

        if step.step_type == "tool_call":
            if step.tool_call is None:
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": "Model returned step_type=tool_call but tool_call was null.",
                    }
                )
                continue

            tool_name = step.tool_call.tool_name
            arguments = step.tool_call.arguments
            call_key = _tool_call_key(tool_name, arguments)

            if call_key in executed_tool_calls:
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": (
                            "This exact tool call has already been executed. "
                            "Use the existing observation or refine the arguments."
                        ),
                    }
                )
                continue

            _execute_and_record_tool(
                iteration=iteration,
                tool_name=tool_name,
                arguments=arguments,
                thought=step.thought,
                source="model",
                scratchpad=scratchpad,
                tool_calls_trace=tool_calls_trace,
            )
            executed_tool_calls.add(call_key)

            continue

        if step.step_type == "final_answer":
            if step.final_answer is None:
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": "Model returned step_type=final_answer but final_answer was null.",
                        "instruction": "Return a complete final_answer object.",
                    }
                )
                continue

            retrieved_chunks = _extract_retrieved_chunks_from_scratchpad(scratchpad)
            tool_observations = _extract_successful_tool_observations(scratchpad)
            missing_required_tools = [
                tool_name
                for tool_name in plan.required_tools
                if not _scratchpad_has_successful_observation(scratchpad, tool_name)
            ]

            if missing_required_tools:
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": (
                            "Final answer is premature. Missing required tools: "
                            + ", ".join(missing_required_tools)
                        ),
                    }
                )
                continue

            if not tool_observations:
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": (
                            "Final answer requires evidence from at least one tool observation."
                        ),
                        "instruction": (
                            "Call search_kb for legal answers or wikipedia_summary for general background "
                            "before final_answer."
                        ),
                    }
                )
                continue

            if plan.requires_legal_grounding:
                retrieval_decision = decide_retrieval_abstention(
                    results=retrieved_chunks,
                    min_top_score=0.25,
                    require_trusted_source=True,
                )

                if retrieval_decision.should_abstain:
                    answer = build_abstention_answer(
                        reason=(
                            retrieval_decision.reason
                            or "Retrieval confidence was too low."
                        ),
                        confidence=retrieval_decision.confidence,
                    )
                    return ReActAgentRun(
                        answer=answer,
                        tool_calls=tool_calls_trace,
                        iterations=iteration,
                    )

            try:
                answer = _validate_final_answer(
                    question=effective_question,
                    final_answer_dict=step.final_answer,
                    retrieved_chunks=retrieved_chunks,
                    tool_observations=tool_observations,
                    config=config,
                    run_check=True,
                    debug=debug,
                    require_citations=plan.requires_legal_grounding,
                    require_trusted_citation=plan.requires_legal_grounding,
                )

                return ReActAgentRun(
                    answer=answer,
                    tool_calls=tool_calls_trace,
                    iterations=iteration,
                )
            except ReActRetryError as exc:
                final_answer_retries += 1

                if final_answer_retries > 1:
                    fallback_answer = build_deterministic_evidence_fallback(
                        question=effective_question,
                        retrieved_chunks=retrieved_chunks,
                        tool_observations=tool_observations,
                    )

                    if fallback_answer is not None:
                        try:
                            answer = _validate_final_answer(
                                question=effective_question,
                                final_answer_dict=fallback_answer.model_dump(),
                                retrieved_chunks=retrieved_chunks,
                                tool_observations=tool_observations,
                                config=config,
                                run_check=False,
                                debug=debug,
                                require_citations=plan.requires_legal_grounding,
                                require_trusted_citation=plan.requires_legal_grounding,
                            )
                            return ReActAgentRun(
                                answer=answer,
                                tool_calls=tool_calls_trace,
                                iterations=iteration,
                            )
                        except ReActAgentError:
                            pass

                    answer = build_abstention_answer(
                        reason=f"Final answer validation failed after retry: {exc}",
                        confidence=0.0,
                    )
                    return ReActAgentRun(
                        answer=answer,
                        tool_calls=tool_calls_trace,
                        iterations=iteration,
                    )

                if debug:
                    print()
                    print("=" * 100)
                    print("FINAL ANSWER VALIDATION ERROR:")
                    print(str(exc))

                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": str(exc),
                        "instruction": (
                            "The draft failed validation. Revise it once using narrower "
                            "claims and exact quotes, or call search_kb with a more specific "
                            "query before returning a corrected final_answer."
                        ),
                    }
                )
                continue
            except ReActAgentError as exc:
                scratchpad.append(
                    {
                        "iteration": iteration,
                        "thought": step.thought,
                        "error": str(exc),
                        "instruction": (
                            "Return a corrected final_answer JSON object with keys: "
                            "answer, citations, confidence, abstained, reasoning_trace."
                        ),
                    }
                )
                continue

    retrieved_chunks = _extract_retrieved_chunks_from_scratchpad(scratchpad)
    tool_observations = _extract_successful_tool_observations(scratchpad)
    fallback_answer = build_deterministic_evidence_fallback(
        question=effective_question,
        retrieved_chunks=retrieved_chunks,
        tool_observations=tool_observations,
    )

    if fallback_answer is not None:
        try:
            answer = _validate_final_answer(
                question=effective_question,
                final_answer_dict=fallback_answer.model_dump(),
                retrieved_chunks=retrieved_chunks,
                tool_observations=tool_observations,
                config=config,
                run_check=False,
                debug=debug,
                require_citations=plan.requires_legal_grounding,
                require_trusted_citation=plan.requires_legal_grounding,
            )
            return ReActAgentRun(
                answer=answer,
                tool_calls=tool_calls_trace,
                iterations=max_iterations,
            )
        except ReActAgentError:
            pass

    answer = build_abstention_answer(
        reason=f"Reached maximum number of ReAct iterations: {max_iterations}.",
        confidence=0.0,
        reasoning_trace=[
            "Ran ReAct loop.",
            f"Stopped after {max_iterations} iterations.",
            "Abstained because the agent did not produce a final answer in time.",
        ],
    )

    return ReActAgentRun(
        answer=answer,
        tool_calls=tool_calls_trace,
        iterations=max_iterations,
    )

def answer_with_react_agent(
    question: str,
    max_iterations: int = 6,
    config: ModelConfig | None = None,
    debug: bool = False,
) -> RAGAnswer:
    run = run_react_agent(
        question=question,
        max_iterations=max_iterations,
        config=config,
        debug=debug,
    )
    return run.answer
