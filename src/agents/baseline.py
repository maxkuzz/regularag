from __future__ import annotations

from json import JSONDecodeError

from pydantic import ValidationError

from src.agents.rag_answerer import build_abstention_answer
from src.llm.model_config import ModelConfig
from src.llm.json_output import parse_json_output
from src.llm.ollama_client import OllamaClientError, ollama_chat_json
from src.schemas.answer import RAGAnswer


S0_SYSTEM_PROMPT = """
You are a baseline compliance assistant. Answer from your model knowledge only.
Do not call tools and do not invent citations. If you are unsure, abstain.

Return only JSON:
{
  "answer": "string",
  "citations": [],
  "confidence": 0.0,
  "abstained": false,
  "reasoning_trace": ["short high-level step"]
}
""".strip()


def answer_without_tools(
    question: str,
    config: ModelConfig | None = None,
) -> RAGAnswer:
    try:
        raw_content = ollama_chat_json(
            messages=[
                {"role": "system", "content": S0_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            config=config,
        )
    except OllamaClientError as exc:
        return build_abstention_answer(
            reason=f"S0 baseline LLM unavailable: {exc}",
            confidence=0.0,
        )

    try:
        payload = parse_json_output(raw_content)
        if isinstance(payload, dict):
            payload["citations"] = []
        answer = RAGAnswer.model_validate(payload)
    except (JSONDecodeError, ValidationError) as exc:
        return build_abstention_answer(
            reason=f"S0 baseline returned invalid structured output: {exc}",
            confidence=0.0,
        )

    if answer.citations:
        return answer.model_copy(update={"citations": []})

    return answer
