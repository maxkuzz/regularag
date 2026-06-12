from __future__ import annotations

import os
import time
from collections import Counter
import re
from typing import Any

from pydantic import ValidationError

from src.agents.rag_answerer import build_abstention_answer
from src.agents.react_agent import (
    ReActAgentError,
    _compact_observation,
    _is_successful_observation,
    _validate_final_answer,
)
from src.agents.self_check import SelfCheckError, run_self_check
from src.guardrails.abstention import decide_retrieval_abstention
from src.guardrails.input_filter import filter_user_input
from src.guardrails.premise import decide_legal_premise_abstention
from src.llm.json_output import parse_json_output
from src.llm.model_config import ModelConfig
from src.llm.ollama_client import OllamaClientError, ollama_chat_json, ollama_chat_text
from src.prompts.multi_agent_prompts import (
    ANSWERER_SYSTEM_PROMPT,
    CALCULATOR_ARGUMENT_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    UNSTRUCTURED_ANSWERER_SYSTEM_PROMPT,
    build_answerer_prompt,
    build_calculator_argument_prompt,
    build_planner_prompt,
    build_unstructured_answerer_prompt,
)
from src.schemas.answer import RAGAnswer
from src.schemas.multi_agent import (
    CriticVerdict,
    ExecutionResult,
    MultiAgentRun,
    PlanStep,
    StateTransition,
    ToolBudget,
    TypedPlan,
    WorkflowState,
)
from src.tools.registry import execute_tool
from src.tools.calculator import calculator


class MultiAgentError(RuntimeError):
    pass


class PlannerAgent:
    """Use an LLM to build a typed plan, then enforce a strict Python budget."""

    MAX_TOTAL_CALLS = 4
    MAX_SEARCH_CALLS = 2
    MAX_CALCULATOR_CALLS = 1
    MAX_EXTERNAL_CALLS = 1

    def __init__(self, config: ModelConfig | None = None, debug: bool = False):
        self.config = config
        self.debug = debug

    def create_plan(
        self,
        question: str,
        revision: int = 0,
        critic_feedback: CriticVerdict | None = None,
    ) -> TypedPlan:
        validation_feedback: str | None = None

        for attempt in range(2):
            try:
                raw_plan = ollama_chat_json(
                    messages=[
                        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": build_planner_prompt(
                                question=question,
                                revision=revision,
                                critic_feedback=(
                                    critic_feedback.model_dump()
                                    if critic_feedback is not None
                                    else None
                                ),
                                validation_feedback=validation_feedback,
                            ),
                        },
                    ],
                    config=self.config,
                    debug=self.debug,
                )
                parsed = parse_json_output(raw_plan)
                proposed_steps = [
                    PlanStep.model_validate(item)
                    for item in parsed.get("steps", [])
                ]
                proposed_budget = ToolBudget.model_validate(parsed.get("budget", {}))
                tool_steps = [
                    step for step in proposed_steps if step.action == "tool_call"
                ]

                if not tool_steps:
                    raise MultiAgentError("Planner returned no tool calls.")

                steps = self._normalize_steps(question, revision, tool_steps)
                self._validate_budget(proposed_budget, steps)
                self._validate_plan_requirements(question, steps)
                break
            except (
                OllamaClientError,
                ValidationError,
                ValueError,
                TypeError,
                AttributeError,
                MultiAgentError,
            ) as exc:
                if attempt == 1 or isinstance(exc, OllamaClientError):
                    raise MultiAgentError(
                        f"Planner could not create a valid typed plan: {exc}"
                    ) from exc

                validation_feedback = str(exc)

        steps.append(
            PlanStep(
                step_id=f"r{revision}-draft",
                action="draft_answer",
                purpose="Create a structured answer from executor observations.",
            )
        )
        return TypedPlan(
            question=question,
            revision=revision,
            steps=steps,
            budget=proposed_budget,
            requires_legal_grounding=bool(parsed.get("requires_legal_grounding", False)),
            notes=[str(item) for item in parsed.get("notes", [])],
        )

    @staticmethod
    def _normalize_steps(
        question: str,
        revision: int,
        steps: list[PlanStep],
    ) -> list[PlanStep]:
        normalized = []

        for index, step in enumerate(steps, start=1):
            arguments = dict(step.arguments)

            if step.tool_name == "search_kb":
                query = str(arguments.get("query", "")).strip()

                if not query or len(query) > 300:
                    query = question

                try:
                    top_k = int(arguments.get("top_k", 5))
                except (TypeError, ValueError):
                    top_k = 5

                arguments = {"query": query, "top_k": min(max(top_k, 5), 8)}

            if step.tool_name == "wikipedia_summary":
                query = str(arguments.get("query", "")).strip()
                arguments = {
                    "query": query if query and len(query) <= 200 else question,
                    "language": "en",
                }

            normalized.append(
                step.model_copy(
                    update={
                        "step_id": f"r{revision}-tool-{index}",
                        "arguments": arguments,
                    }
                )
            )

        return normalized

    @staticmethod
    def _validate_plan_requirements(question: str, steps: list[PlanStep]) -> None:
        for step in steps:
            if step.tool_name is None:
                raise MultiAgentError("Every tool_call step must specify tool_name.")

        lowered = question.lower()
        has_number = bool(re.search(r"\d", question))
        asks_for_arithmetic = any(
            marker in lowered
            for marker in [
                "%",
                "calculate",
                "what amount",
                "which is higher",
                "maximum fine",
                "turnover",
            ]
        )

        if (
            has_number
            and asks_for_arithmetic
            and not any(step.tool_name == "calculator" for step in steps)
        ):
            raise MultiAgentError(
                "The question requires arithmetic. Add a calculator tool step "
                "with a simple expression and update the declared budget."
            )

    def _validate_budget(self, budget: ToolBudget, steps: list[PlanStep]) -> None:
        counts = Counter(step.tool_name for step in steps)

        if (
            budget.max_total_calls > self.MAX_TOTAL_CALLS
            or budget.max_search_calls > self.MAX_SEARCH_CALLS
            or budget.max_calculator_calls > self.MAX_CALCULATOR_CALLS
            or budget.max_external_calls > self.MAX_EXTERNAL_CALLS
        ):
            raise MultiAgentError("Planner requested a tool budget above the workflow limit.")

        if (
            len(steps) > budget.max_total_calls
            or counts["search_kb"] > budget.max_search_calls
            or counts["calculator"] > budget.max_calculator_calls
            or counts["wikipedia_summary"] > budget.max_external_calls
        ):
            raise MultiAgentError("Planner steps exceed the declared tool budget.")


class ExecutorAgent:
    """Execute typed steps and return structured intermediate results."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        debug: bool = False,
        structured_output: bool = True,
    ):
        self.config = config
        self.debug = debug
        self.structured_output = structured_output

    def execute_plan(
        self,
        plan: TypedPlan,
        previous_observations: list[dict[str, Any]] | None = None,
        critic_feedback: CriticVerdict | None = None,
    ) -> tuple[
        RAGAnswer | None,
        list[ExecutionResult],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        observations = list(previous_observations or [])
        results: list[ExecutionResult] = []
        tool_calls: list[dict[str, Any]] = []
        used = Counter()

        for step in plan.steps:
            if step.action == "draft_answer":
                try:
                    answer = self._draft_answer(
                        plan,
                        observations,
                        critic_feedback=critic_feedback,
                    )
                    results.append(
                        ExecutionResult(
                            step_id=step.step_id,
                            action=step.action,
                            status="completed",
                        )
                    )
                    return answer, results, tool_calls, observations
                except MultiAgentError as exc:
                    results.append(
                        ExecutionResult(
                            step_id=step.step_id,
                            action=step.action,
                            status="failed",
                            error=str(exc),
                        )
                    )
                    return None, results, tool_calls, observations

            tool_name = step.tool_name

            if tool_name is None:
                results.append(
                    ExecutionResult(
                        step_id=step.step_id,
                        action=step.action,
                        status="failed",
                        error="Tool step has no tool_name.",
                    )
                )
                return None, results, tool_calls, observations

            used["total"] += 1
            used[tool_name] += 1

            if self._budget_exceeded(plan.budget, used):
                error = f"Tool budget exceeded before executing {tool_name}."
                results.append(
                    ExecutionResult(
                        step_id=step.step_id,
                        action=step.action,
                        status="failed",
                        error=error,
                    )
                )
                return None, results, tool_calls, observations

            arguments = dict(step.arguments)

            if tool_name == "calculator":
                try:
                    arguments = self._resolve_calculator_arguments(
                        question=plan.question,
                        observations=observations,
                        proposed_arguments=arguments,
                    )
                except MultiAgentError as exc:
                    results.append(
                        ExecutionResult(
                            step_id=step.step_id,
                            action=step.action,
                            status="failed",
                            error=str(exc),
                        )
                    )
                    return None, results, tool_calls, observations

            started = time.perf_counter()
            observation = execute_tool(tool_name=tool_name, arguments=arguments)
            latency_seconds = time.perf_counter() - started
            compact_observation = _compact_observation(observation)
            observations.append(compact_observation)
            trace = {
                "plan_revision": plan.revision,
                "step_id": step.step_id,
                "source": "multi_agent_executor",
                "tool_name": tool_name,
                "arguments": arguments,
                "error": observation.get("error"),
                "latency_seconds": latency_seconds,
            }

            if tool_name == "search_kb":
                trace["retrieved_chunk_ids"] = [
                    chunk.get("chunk_id")
                    for chunk in observation.get("results", [])
                    if chunk.get("chunk_id")
                ]
            elif tool_name == "calculator":
                trace["result"] = observation.get("result")
            elif tool_name == "wikipedia_summary":
                trace["background_observation"] = compact_observation

            tool_calls.append(trace)
            error = self._validate_tool_observation(
                plan=plan,
                tool_name=tool_name,
                observation=observation,
            )
            results.append(
                ExecutionResult(
                    step_id=step.step_id,
                    action=step.action,
                    status="failed" if error else "completed",
                    observation=compact_observation,
                    error=error,
                )
            )

            if error:
                return None, results, tool_calls, observations

        return None, results, tool_calls, observations

    @staticmethod
    def _budget_exceeded(budget: ToolBudget, used: Counter) -> bool:
        return (
            used["total"] > budget.max_total_calls
            or used["search_kb"] > budget.max_search_calls
            or used["calculator"] > budget.max_calculator_calls
            or used["wikipedia_summary"] > budget.max_external_calls
        )

    def _resolve_calculator_arguments(
        self,
        question: str,
        observations: list[dict[str, Any]],
        proposed_arguments: dict[str, Any],
    ) -> dict[str, Any]:
        validation_feedback: str | None = None

        for attempt in range(2):
            try:
                raw_arguments = ollama_chat_json(
                    messages=[
                        {
                            "role": "system",
                            "content": CALCULATOR_ARGUMENT_SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": build_calculator_argument_prompt(
                                question=question,
                                observations=observations,
                                proposed_expression=str(
                                    proposed_arguments.get("expr", "")
                                ),
                                validation_feedback=validation_feedback,
                            ),
                        },
                    ],
                    config=self.config,
                    debug=self.debug,
                )
                parsed = parse_json_output(raw_arguments)
                expression = str(parsed.get("expr", "")).strip()
            except (OllamaClientError, ValueError, TypeError, AttributeError) as exc:
                raise MultiAgentError(
                    f"Executor could not resolve calculator arguments: {exc}"
                ) from exc

            if not expression:
                validation_feedback = "Expression is empty."
                continue

            validation = calculator(expression)

            if validation.get("error") is None:
                return {"expr": expression}

            validation_feedback = (
                f"Expression was rejected: {validation['error']}. "
                "Return arithmetic only, without function calls."
            )

        raise MultiAgentError(
            "Executor could not resolve a safe calculator expression: "
            f"{validation_feedback}"
        )

    @staticmethod
    def _validate_tool_observation(
        plan: TypedPlan,
        tool_name: str,
        observation: dict[str, Any],
    ) -> str | None:
        if not _is_successful_observation(observation):
            return observation.get("error") or f"{tool_name} returned no usable result."

        if tool_name != "search_kb":
            return None

        chunks = observation.get("results", [])
        premise = decide_legal_premise_abstention(plan.question, chunks)

        if premise.should_abstain:
            return premise.reason or "The legal premise was not supported by the KB."

        retrieval = decide_retrieval_abstention(
            results=chunks,
            min_top_score=0.25,
            require_trusted_source=True,
        )

        if retrieval.should_abstain:
            return retrieval.reason or "Retrieval confidence was too low."

        return None

    def _draft_answer(
        self,
        plan: TypedPlan,
        observations: list[dict[str, Any]],
        critic_feedback: CriticVerdict | None = None,
    ) -> RAGAnswer:
        if not self.structured_output:
            return self._draft_unstructured_answer(
                plan=plan,
                observations=observations,
                critic_feedback=critic_feedback,
            )

        chunks = _extract_chunks(observations)
        validation_feedback: str | None = None

        for attempt in range(2):
            try:
                raw_answer = ollama_chat_json(
                    messages=[
                        {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": build_answerer_prompt(
                                plan.question,
                                _compact_answerer_observations(observations),
                                validation_feedback=validation_feedback,
                                critic_feedback=(
                                    critic_feedback.model_dump()
                                    if critic_feedback is not None
                                    else None
                                ),
                            ),
                        },
                    ],
                    config=self.config,
                    debug=self.debug,
                )
                answer = RAGAnswer.model_validate(parse_json_output(raw_answer))
                return _validate_final_answer(
                    question=plan.question,
                    final_answer_dict=answer.model_dump(),
                    retrieved_chunks=chunks,
                    tool_observations=observations,
                    config=self.config,
                    run_check=False,
                    debug=self.debug,
                    require_citations=bool(chunks),
                    require_trusted_citation=bool(chunks),
                )
            except (
                OllamaClientError,
                ValidationError,
                ValueError,
                ReActAgentError,
            ) as exc:
                if attempt == 1 or isinstance(exc, OllamaClientError):
                    raise MultiAgentError(
                        f"Executor could not create a valid draft: {exc}"
                    ) from exc

                validation_feedback = str(exc)

        raise MultiAgentError("Executor could not create a valid draft.")

    def _draft_unstructured_answer(
        self,
        plan: TypedPlan,
        observations: list[dict[str, Any]],
        critic_feedback: CriticVerdict | None = None,
    ) -> RAGAnswer:
        try:
            raw_answer = ollama_chat_text(
                messages=[
                    {"role": "system", "content": UNSTRUCTURED_ANSWERER_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_unstructured_answerer_prompt(
                            plan.question,
                            _compact_answerer_observations(observations),
                            critic_feedback=(
                                critic_feedback.model_dump()
                                if critic_feedback is not None
                                else None
                            ),
                        ),
                    },
                ],
                config=self.config,
                debug=self.debug,
            )
        except OllamaClientError as exc:
            raise MultiAgentError(
                f"Executor could not create an unstructured draft: {exc}"
            ) from exc

        text = raw_answer.strip()

        if not text:
            raise MultiAgentError("Executor returned an empty unstructured draft.")

        return RAGAnswer(
            answer=text,
            citations=[],
            confidence=0.5,
            abstained="insufficient" in text.lower(),
            reasoning_trace=["Generated plain-text answer in structured-output ablation mode."],
        )

class CriticAgent:
    """Independently approve, veto, or reject an executor draft."""

    def __init__(self, config: ModelConfig | None = None, debug: bool = False):
        self.config = config
        self.debug = debug

    def review(
        self,
        question: str,
        answer: RAGAnswer,
        observations: list[dict[str, Any]],
        allow_replan: bool,
    ) -> CriticVerdict:
        if answer.abstained:
            return CriticVerdict(
                approved=False,
                action="replan" if allow_replan else "abstain",
                notes="Executor abstained; replan with additional or corrected tool steps.",
            )

        try:
            check = run_self_check(
                question=question,
                answer=answer,
                retrieved_chunks=_extract_chunks(observations),
                tool_observations=observations,
                config=self.config,
                debug=self.debug,
            )
        except SelfCheckError as exc:
            return CriticVerdict(
                approved=False,
                action="replan" if allow_replan else "abstain",
                notes=f"Critic could not verify the answer: {exc}",
            )

        if check.supported:
            return CriticVerdict(
                approved=True,
                action="approve",
                notes=check.notes,
            )

        return CriticVerdict(
            approved=False,
            action="replan" if allow_replan else "abstain",
            unsupported_claims=check.unsupported_claims,
            missing_citations=check.missing_citations,
            notes=check.notes,
        )


class MultiAgentWorkflow:
    """Explicit Planner -> Executor -> Critic state machine for assignment C.1."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        debug: bool = False,
        max_replans: int = 1,
        disable_critic: bool = False,
        structured_output: bool = True,
        planner: PlannerAgent | None = None,
        executor: ExecutorAgent | None = None,
        critic: CriticAgent | None = None,
    ):
        if max_replans < 0:
            raise ValueError("max_replans cannot be negative.")

        self.config = config
        self.debug = debug
        self.max_replans = max_replans
        self.disable_critic = disable_critic
        self.structured_output = structured_output
        self.planner = planner or PlannerAgent(config=config, debug=debug)
        self.executor = executor or ExecutorAgent(
            config=config,
            debug=debug,
            structured_output=structured_output,
        )
        self.critic = critic or CriticAgent(
            config=_build_critic_config(config),
            debug=debug,
        )

    def run(self, question: str) -> MultiAgentRun:
        state = WorkflowState.RECEIVED
        transitions: list[StateTransition] = []
        plans: list[TypedPlan] = []
        execution_results: list[ExecutionResult] = []
        critic_verdicts: list[CriticVerdict] = []
        tool_calls: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []
        draft: RAGAnswer | None = None

        def transition(
            next_state: WorkflowState,
            event: str,
            details: dict[str, Any] | None = None,
        ) -> None:
            nonlocal state
            item = StateTransition(
                from_state=state,
                to_state=next_state,
                event=event,
                details=details or {},
            )
            transitions.append(item)
            state = next_state

            if self.debug:
                print(item.model_dump_json())

        input_decision = filter_user_input(question)

        if not input_decision.allowed:
            transition(WorkflowState.ABSTAINED, "input_guardrail_rejected")
            return self._build_run(
                answer=build_abstention_answer(
                    reason=f"Input rejected by guardrail: {input_decision.reason}",
                    confidence=0.0,
                ),
                state=state,
                plans=plans,
                execution_results=execution_results,
                critic_verdicts=critic_verdicts,
                tool_calls=tool_calls,
                transitions=transitions,
            )

        effective_question = input_decision.sanitized_question or question
        feedback: CriticVerdict | None = None

        for revision in range(self.max_replans + 1):
            transition(
                WorkflowState.PLANNING if revision == 0 else WorkflowState.REPLANNING,
                "create_typed_plan" if revision == 0 else "critic_veto_requested_replan",
                {"revision": revision},
            )
            try:
                plan = self.planner.create_plan(
                    question=effective_question,
                    revision=revision,
                    critic_feedback=feedback,
                )
            except MultiAgentError as exc:
                transition(WorkflowState.ABSTAINED, "planner_failed", {"reason": str(exc)})
                return self._build_run(
                    answer=build_abstention_answer(reason=str(exc), confidence=0.0),
                    state=state,
                    plans=plans,
                    execution_results=execution_results,
                    critic_verdicts=critic_verdicts,
                    tool_calls=tool_calls,
                    transitions=transitions,
                )
            plans.append(plan)
            transition(
                WorkflowState.EXECUTING,
                "plan_ready",
                {
                    "revision": revision,
                    "steps": [step.model_dump() for step in plan.steps],
                    "budget": plan.budget.model_dump(),
                },
            )
            draft, new_results, new_tool_calls, observations = self.executor.execute_plan(
                plan=plan,
                previous_observations=observations,
                critic_feedback=feedback,
            )
            execution_results.extend(new_results)
            tool_calls.extend(new_tool_calls)

            if draft is None:
                error = next(
                    (result.error for result in reversed(new_results) if result.error),
                    "Executor did not produce a draft.",
                )

                if revision < self.max_replans:
                    feedback = CriticVerdict(
                        approved=False,
                        action="replan",
                        notes=f"Executor failed before critic review: {error}",
                    )
                    continue

                transition(WorkflowState.ABSTAINED, "executor_failed", {"reason": error})
                return self._build_run(
                    answer=build_abstention_answer(reason=error, confidence=0.0),
                    state=state,
                    plans=plans,
                    execution_results=execution_results,
                    critic_verdicts=critic_verdicts,
                    tool_calls=tool_calls,
                    transitions=transitions,
                )

            transition(WorkflowState.DRAFTING, "executor_created_draft")

            if self.disable_critic:
                transition(WorkflowState.COMPLETED, "critic_disabled_answer_accepted")
                return self._build_run(
                    answer=draft,
                    state=state,
                    plans=plans,
                    execution_results=execution_results,
                    critic_verdicts=critic_verdicts,
                    tool_calls=tool_calls,
                    transitions=transitions,
                )

            transition(WorkflowState.CRITIC_REVIEW, "submit_draft_to_critic")
            verdict = self.critic.review(
                question=effective_question,
                answer=draft,
                observations=observations,
                allow_replan=revision < self.max_replans,
            )
            critic_verdicts.append(verdict)

            if verdict.approved:
                transition(WorkflowState.COMPLETED, "critic_approved_answer")
                return self._build_run(
                    answer=draft,
                    state=state,
                    plans=plans,
                    execution_results=execution_results,
                    critic_verdicts=critic_verdicts,
                    tool_calls=tool_calls,
                    transitions=transitions,
                )

            feedback = verdict

            if verdict.action != "replan":
                transition(WorkflowState.ABSTAINED, "critic_rejected_answer")
                return self._build_run(
                    answer=build_abstention_answer(
                        reason="Critic rejected the final answer after verification.",
                        confidence=0.0,
                    ),
                    state=state,
                    plans=plans,
                    execution_results=execution_results,
                    critic_verdicts=critic_verdicts,
                    tool_calls=tool_calls,
                    transitions=transitions,
                )

        transition(WorkflowState.ABSTAINED, "replanning_budget_exhausted")
        return self._build_run(
            answer=build_abstention_answer(
                reason="Critic veto remained unresolved after replanning.",
                confidence=0.0,
            ),
            state=state,
            plans=plans,
            execution_results=execution_results,
            critic_verdicts=critic_verdicts,
            tool_calls=tool_calls,
            transitions=transitions,
        )

    @staticmethod
    def _build_run(
        *,
        answer: RAGAnswer,
        state: WorkflowState,
        plans: list[TypedPlan],
        execution_results: list[ExecutionResult],
        critic_verdicts: list[CriticVerdict],
        tool_calls: list[dict[str, Any]],
        transitions: list[StateTransition],
    ) -> MultiAgentRun:
        return MultiAgentRun(
            answer=answer,
            tool_calls=tool_calls,
            iterations=len(plans),
            final_state=state,
            plans=plans,
            execution_results=execution_results,
            critic_verdicts=critic_verdicts,
            state_transitions=transitions,
        )


def _extract_chunks(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()

    for observation in observations:
        if observation.get("tool") != "search_kb":
            continue

        for chunk in observation.get("results", []):
            chunk_id = str(chunk.get("chunk_id", ""))

            if not chunk_id or chunk_id in seen:
                continue

            chunks.append(chunk)
            seen.add(chunk_id)

    return chunks


def _compact_answerer_observations(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    search_chunks = _extract_chunks(observations)

    if search_chunks:
        compact.append(
            {
                "tool": "search_kb",
                "results": search_chunks,
                "error": None,
            }
        )

    seen_non_search: set[str] = set()

    for observation in reversed(observations):
        tool_name = str(observation.get("tool", ""))

        if not tool_name or tool_name == "search_kb" or tool_name in seen_non_search:
            continue

        compact.append(observation)
        seen_non_search.add(tool_name)

    return compact


def _build_critic_config(answer_config: ModelConfig | None) -> ModelConfig:
    return ModelConfig(
        name=os.getenv(
            "OLLAMA_CRITIC_MODEL",
            os.getenv("OLLAMA_JUDGE_MODEL", "ministral-3:8b-cloud"),
        )
    )


def run_multi_agent(
    question: str,
    config: ModelConfig | None = None,
    debug: bool = False,
    max_replans: int = 1,
    disable_critic: bool = False,
    structured_output: bool = True,
) -> MultiAgentRun:
    return MultiAgentWorkflow(
        config=config,
        debug=debug,
        max_replans=max_replans,
        disable_critic=disable_critic,
        structured_output=structured_output,
    ).run(question)
