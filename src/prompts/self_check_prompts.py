from __future__ import annotations

import json
from typing import Any

from src.schemas.answer import RAGAnswer


SELF_CHECK_SYSTEM_PROMPT = """
You are a strict evidence-checking assistant.

Your task is to check whether a generated answer is fully supported by the provided retrieved knowledge-base chunks and tool observations.

Return only valid JSON matching this schema:
{
  "supported": true,
  "unsupported_claims": ["string"],
  "missing_citations": ["string"],
  "notes": "string"
}

Rules:
- Check only factual/legal claims in the answer.
- Ignore style, formatting, and wording issues.
- A claim is supported only if it can be verified from the retrieved chunks.
- Citations must refer to the provided chunks.
- Calculator and Wikipedia observations may support arithmetic or short background claims.
- Wikipedia observations are not legal authority and must not support legal conclusions.
- If the answer contains numbers, percentages, legal thresholds, obligations, exceptions, or article references, verify them carefully.
- If any important claim is unsupported, set supported=false.
- Do not use external knowledge.
- Do not reveal hidden reasoning. Keep notes short and high-level.
""".strip()


def build_self_check_prompt(
    question: str,
    answer: RAGAnswer,
    retrieved_chunks: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]] | None = None,
    max_chars_per_chunk: int = 2000,
) -> str:
    compact_chunks = []

    for chunk in retrieved_chunks:
        compact_chunks.append(
            {
                "doc_id": chunk.get("doc_id"),
                "chunk_id": chunk.get("chunk_id"),
                "title": chunk.get("title"),
                "trusted": chunk.get("trusted"),
                "status": chunk.get("status"),
                "text": chunk.get("text", "")[:max_chars_per_chunk],
            }
        )

    compact_observations = []

    for observation in tool_observations or []:
        if observation.get("tool") == "search_kb":
            compact_observations.append(
                {
                    "tool": "search_kb",
                    "query": observation.get("query"),
                    "top_k": observation.get("top_k"),
                    "result_count": len(observation.get("results", [])),
                    "error": observation.get("error"),
                }
            )
            continue

        compact_observations.append(observation)

    payload = {
        "question": question,
        "answer_to_check": answer.model_dump(),
        "retrieved_chunks": compact_chunks,
        "tool_observations": compact_observations,
    }

    return json.dumps(payload, ensure_ascii=False, indent=2)
