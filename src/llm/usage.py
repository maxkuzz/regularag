from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class LLMUsageEvent:
    model: str
    call_type: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float


_EVENTS: list[LLMUsageEvent] = []


def reset_usage() -> None:
    _EVENTS.clear()


def record_usage(
    *,
    model: str,
    call_type: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    latency_seconds: float,
) -> None:
    prompt_tokens = int(prompt_tokens or 0)
    completion_tokens = int(completion_tokens or 0)

    _EVENTS.append(
        LLMUsageEvent(
            model=model,
            call_type=call_type,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_seconds=float(latency_seconds),
        )
    )


def get_usage_events() -> list[dict[str, Any]]:
    return [asdict(event) for event in _EVENTS]


def summarize_usage() -> dict[str, Any]:
    events = get_usage_events()

    return {
        "llm_calls": len(events),
        "prompt_tokens": sum(event["prompt_tokens"] for event in events),
        "completion_tokens": sum(event["completion_tokens"] for event in events),
        "total_tokens": sum(event["total_tokens"] for event in events),
        "llm_latency_seconds": sum(event["latency_seconds"] for event in events),
        "events": events,
    }
