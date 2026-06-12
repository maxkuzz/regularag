from __future__ import annotations

import re
from math import isclose
from dataclasses import dataclass
from typing import Any

from src.schemas.answer import RAGAnswer


@dataclass
class ArithmeticValidationResult:
    passed: bool
    errors: list[str]


def _extract_amounts(text: str) -> list[float]:
    amounts = []

    matches = re.findall(
        r"(\d[\d,\s]*(?:\.\d+)?)\s*(million|billion)?",
        text,
        flags=re.IGNORECASE,
    )

    for raw_amount, unit in matches:
        normalized = raw_amount.replace(",", "").replace(" ", "")

        try:
            amount = float(normalized)
        except ValueError:
            continue

        if unit.lower() == "million":
            amount *= 1_000_000
        elif unit.lower() == "billion":
            amount *= 1_000_000_000

        amounts.append(amount)

    return amounts


def _compact_number_text(text: str) -> str:
    return re.sub(r"[\s,]", "", text)


def validate_answer_arithmetic(
    question: str,
    answer: RAGAnswer,
    tool_observations: list[dict[str, Any]],
) -> ArithmeticValidationResult:
    """
    Validate the common AI Act fine comparison deterministically.

    LLM self-checks are useful, but they must not be trusted for basic numeric
    comparisons when calculator output is already available.
    """
    calculator_results = [
        float(observation["result"])
        for observation in tool_observations
        if observation.get("tool") == "calculator"
        and isinstance(observation.get("result"), (int, float))
    ]

    if answer.abstained:
        return ArithmeticValidationResult(passed=True, errors=[])

    lowered_question = question.lower()

    if "fine" not in lowered_question or "prohibited" not in lowered_question:
        return ArithmeticValidationResult(passed=True, errors=[])

    if calculator_results:
        calculated_amount = calculator_results[-1]
    else:
        turnover_candidates = [
            amount
            for amount in _extract_amounts(question)
            if amount >= 1000
        ]

        if not turnover_candidates:
            return ArithmeticValidationResult(passed=True, errors=[])

        calculated_amount = max(turnover_candidates) * 0.07

    fixed_cap = 35_000_000.0
    expected_maximum = max(calculated_amount, fixed_cap)
    answer_amounts = _extract_amounts(answer.answer)
    errors = []

    turnover_candidates = [
        amount
        for amount in _extract_amounts(question)
        if amount >= 1000
    ]

    if calculator_results and turnover_candidates:
        expected_calculation = max(turnover_candidates) * 0.07

        if not isclose(
            calculated_amount,
            expected_calculation,
            rel_tol=1e-9,
            abs_tol=0.01,
        ):
            errors.append(
                "Calculator observation does not match the prohibited-practice "
                f"7% calculation: expected EUR {expected_calculation:,.0f}."
            )

    if calculator_results and not any(
        isclose(amount, calculated_amount, rel_tol=1e-9, abs_tol=0.01)
        for amount in answer_amounts
    ):
        errors.append(
            "The answer does not state the calculator result: "
            f"EUR {calculated_amount:,.0f}."
        )

    if not any(
        isclose(amount, expected_maximum, rel_tol=1e-9, abs_tol=0.01)
        for amount in answer_amounts
    ):
        errors.append(
            "The answer does not state the correct maximum fine: "
            f"EUR {expected_maximum:,.0f}."
        )

    compact_answer = _compact_number_text(answer.answer)
    calculated_text = f"{calculated_amount:.0f}"
    fixed_cap_text = f"{fixed_cap:.0f}"
    expected_maximum_text = f"{expected_maximum:.0f}"

    explicitly_states_applicable_maximum = bool(
        re.search(
            rf"(?:applicable|higher|greater|maximum).{{0,80}}{expected_maximum_text}",
            compact_answer,
            flags=re.IGNORECASE,
        )
        or re.search(
            rf"{expected_maximum_text}.{{0,80}}(?:applicable|higher|greater|maximum)",
            compact_answer,
            flags=re.IGNORECASE,
        )
    )

    if not explicitly_states_applicable_maximum:
        errors.append(
            "The answer must explicitly state the applicable higher maximum: "
            f"EUR {expected_maximum:,.0f}."
        )

    if calculated_amount < fixed_cap and re.search(
        rf"{calculated_text}.{{0,100}}"
        rf"(?:exceeds|ishigherthan|isgreaterthan).{{0,100}}{fixed_cap_text}",
        compact_answer,
        flags=re.IGNORECASE,
    ):
        errors.append(
            "The answer incorrectly claims that the calculated percentage "
            "amount exceeds the fixed EUR 35,000,000 cap."
        )

    return ArithmeticValidationResult(
        passed=not errors,
        errors=errors,
    )


def validate_ai_act_penalty_tier(
    question: str,
    answer: RAGAnswer,
) -> ArithmeticValidationResult:
    lowered_question = question.lower()

    if answer.abstained or "ai act" not in lowered_question:
        return ArithmeticValidationResult(passed=True, errors=[])

    asks_about_penalties = "penalt" in lowered_question or "fine" in lowered_question
    asks_about_prohibited = "prohibited" in lowered_question or "article 5" in lowered_question
    asks_about_gpai = (
        "general-purpose" in lowered_question
        or "general purpose" in lowered_question
    )
    asks_about_other_obligations = "other than article 5" in lowered_question
    asks_broad_penalty_question = asks_about_penalties and not re.search(
        r"\barticle\s+\d+\b",
        lowered_question,
    ) and not asks_about_gpai and not asks_about_other_obligations

    if (
        not (asks_about_prohibited or asks_broad_penalty_question)
        or asks_about_other_obligations
    ):
        return ArithmeticValidationResult(passed=True, errors=[])

    amounts = _extract_amounts(answer.answer)
    has_top_fixed_cap = 35_000_000.0 in amounts
    has_top_percentage = bool(re.search(r"\b7\s*%", answer.answer))
    errors = []

    if not has_top_fixed_cap or not has_top_percentage:
        errors.append(
            "The AI Act prohibited-practice tier must state EUR 35,000,000 "
            "or 7% of worldwide annual turnover, whichever is higher."
        )

    return ArithmeticValidationResult(
        passed=not errors,
        errors=errors,
    )
