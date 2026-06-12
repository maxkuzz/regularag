from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.schemas.answer import RAGAnswer


class WorkflowState(str, Enum):
    RECEIVED = "received"
    PLANNING = "planning"
    EXECUTING = "executing"
    DRAFTING = "drafting"
    CRITIC_REVIEW = "critic_review"
    REPLANNING = "replanning"
    COMPLETED = "completed"
    ABSTAINED = "abstained"
    FAILED = "failed"


class ToolBudget(BaseModel):
    max_total_calls: int = Field(..., ge=0)
    max_search_calls: int = Field(..., ge=0)
    max_calculator_calls: int = Field(..., ge=0)
    max_external_calls: int = Field(..., ge=0)


class PlanStep(BaseModel):
    step_id: str
    action: Literal["tool_call", "draft_answer"]
    purpose: str
    tool_name: Literal["search_kb", "calculator", "wikipedia_summary"] | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class TypedPlan(BaseModel):
    question: str
    revision: int = Field(..., ge=0)
    steps: list[PlanStep]
    budget: ToolBudget
    requires_legal_grounding: bool = False
    notes: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    step_id: str
    action: str
    status: Literal["completed", "failed", "skipped"]
    observation: dict[str, Any] | None = None
    error: str | None = None


class CriticVerdict(BaseModel):
    approved: bool
    action: Literal["approve", "replan", "abstain"]
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    notes: str = ""


class StateTransition(BaseModel):
    from_state: WorkflowState
    to_state: WorkflowState
    event: str
    details: dict[str, Any] = Field(default_factory=dict)


class MultiAgentRun(BaseModel):
    answer: RAGAnswer
    tool_calls: list[dict[str, Any]]
    iterations: int
    final_state: WorkflowState
    plans: list[TypedPlan]
    execution_results: list[ExecutionResult]
    critic_verdicts: list[CriticVerdict]
    state_transitions: list[StateTransition]
