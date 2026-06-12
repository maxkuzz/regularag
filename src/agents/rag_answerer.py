from __future__ import annotations

from json import JSONDecodeError
import re

from typing import Any

from pydantic import ValidationError

from src.llm.model_config import ModelConfig
from src.llm.json_output import parse_json_output
from src.llm.ollama_client import OllamaClientError, ollama_chat_json
from src.prompts.rag_prompts import SYSTEM_PROMPT, build_user_prompt
from src.schemas.answer import RAGAnswer
from src.tools.search_kb import search_kb
from src.guardrails.input_filter import filter_user_input
from src.guardrails.document_filter import sanitize_chunks_for_model
from src.guardrails.abstention import decide_retrieval_abstention
from src.guardrails.arithmetic import (
    validate_ai_act_penalty_tier,
    validate_answer_arithmetic,
)
from src.guardrails.output_filter import validate_answer_output
from src.guardrails.premise import decide_legal_premise_abstention

class RAGAnswerError(RuntimeError):
    pass


def _find_chunk_by_id(chunks: list[dict[str, Any]], chunk_id: str) -> dict[str, Any] | None:
    for chunk in chunks:
        if chunk.get("chunk_id") == chunk_id:
            return chunk
    return None


def normalize_for_match(text: str) -> str:
    """
    Normalize text for robust citation matching.
    Removes formatting differences caused by PDF/HTML extraction and LLM output.
    """
    replacements = {
        "\u00a0": " ",  # non-breaking space
        "\u202f": " ",  # narrow no-break space
        "\u2009": " ",  # thin space
        "\u200a": " ",  # hair space

        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign

        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2018": "'",
        "\u2019": "'",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Normalize spaces around percent signs and numbers
    text = text.replace("€", "EUR")

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)

    # Normalize comma-separated numbers: 35,000,000 -> 35000000
    # But keep normal text unchanged.
    text = re.sub(
        r"(?<=\d),(?=\d{3}\b)",
        "",
        text,
    )

    return text.strip()

def normalize_char(ch: str) -> str:
    replacements = {
        "\u00a0": " ",
        "\u202f": " ",
        "\u2009": " ",
        "\u200a": " ",

        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",

        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2018": "'",
        "\u2019": "'",
    }

    return replacements.get(ch, ch)


def build_normalized_char_map(text: str) -> tuple[str, list[int]]:
    normalized_chars = []
    char_map = []

    previous_was_space = False

    for original_idx, ch in enumerate(text):
        ch = normalize_char(ch)

        if ch in {"*", "`"}:
            continue

        if ch.isspace():
            if previous_was_space:
                continue
            normalized_chars.append(" ")
            char_map.append(original_idx)
            previous_was_space = True
        else:
            normalized_chars.append(ch)
            char_map.append(original_idx)
            previous_was_space = False

    while normalized_chars and normalized_chars[0] == " ":
        normalized_chars.pop(0)
        char_map.pop(0)

    while normalized_chars and normalized_chars[-1] == " ":
        normalized_chars.pop()
        char_map.pop()

    return "".join(normalized_chars), char_map


def find_exact_quote_in_chunk(
    quote: str,
    chunk_text: str,
) -> str | None:
    """
    Try to find an exact quote substring in the original chunk text.

    Strategy:
    1. Exact substring match.
    2. Substring match after one-to-one punctuation and whitespace normalization.

    Returns exact substring from original chunk_text or None.
    """
    if not quote.strip():
        return None

    if quote in chunk_text:
        return quote

    normalized_quote, _ = build_normalized_char_map(quote)
    normalized_chunk, char_map = build_normalized_char_map(chunk_text)

    pos = normalized_chunk.find(normalized_quote)
    if pos != -1:
        start_original = char_map[pos]
        end_norm = pos + len(normalized_quote) - 1
        end_original = char_map[min(end_norm, len(char_map) - 1)] + 1
        return chunk_text[start_original:end_original]

    quote_tokens = re.findall(r"[A-Za-z0-9]+", normalized_quote)
    chunk_token_matches = list(re.finditer(r"[A-Za-z0-9]+", normalized_chunk))
    chunk_tokens = [match.group(0) for match in chunk_token_matches]

    if len(quote_tokens) >= 5:
        lowered_quote_tokens = [token.lower() for token in quote_tokens]
        lowered_chunk_tokens = [token.lower() for token in chunk_tokens]

        for start in range(len(lowered_chunk_tokens) - len(lowered_quote_tokens) + 1):
            end = start + len(lowered_quote_tokens)

            if lowered_chunk_tokens[start:end] != lowered_quote_tokens:
                continue

            normalized_start = chunk_token_matches[start].start()
            normalized_end = chunk_token_matches[end - 1].end() - 1
            start_original = char_map[normalized_start]
            end_original = char_map[normalized_end] + 1
            return chunk_text[start_original:end_original]

    return None

def validate_citations_against_chunks(
    answer: RAGAnswer,
    chunks: list[dict[str, Any]],
) -> tuple[RAGAnswer, list[str]]:
    """
    Validates citations:
    - cited chunk_id exists in retrieved chunks
    - cited doc_id matches the chunk
    - quote is an exact or formatting-normalized substring of the chunk text

    Returns:
        repaired_answer, errors
    """
    errors = []
    repaired_citations = []

    for citation in answer.citations:
        chunk = _find_chunk_by_id(chunks, citation.chunk_id)

        if chunk is None:
            errors.append(f"Unknown chunk_id: {citation.chunk_id}")
            continue

        actual_doc_id = str(chunk.get("doc_id"))

        if citation.doc_id != actual_doc_id:
            errors.append(
                f"doc_id mismatch for chunk_id={citation.chunk_id}: "
                f"citation doc_id={citation.doc_id}, actual doc_id={actual_doc_id}"
            )
            continue

        exact_quote = find_exact_quote_in_chunk(
            quote=citation.quote,
            chunk_text=chunk.get("text", ""),
        )

        if exact_quote is None:
            errors.append(
                f"Quote is not an exact substring for chunk_id={citation.chunk_id}"
            )
            continue

        repaired_citations.append(
            citation.model_copy(
                update={
                    "quote": exact_quote,
                }
            )
        )

    repaired_answer = answer.model_copy(
        update={"citations": repaired_citations}
    )

    return repaired_answer, errors


def build_abstention_answer(
    reason: str,
    confidence: float = 0.0,
    reasoning_trace: list[str] | None = None,
) -> RAGAnswer:
    return RAGAnswer(
        answer="I don't know based on the available sources.",
        citations=[],
        confidence=confidence,
        abstained=True,
        reasoning_trace=reasoning_trace or [
            "Searched the knowledge base.",
            reason,
            "Abstained because the available evidence was insufficient.",
        ],
    )


def answer_with_rag(
    question: str,
    top_k: int = 5,
    min_top_score: float = 0.25,
    config: ModelConfig | None = None,
) -> RAGAnswer:
    """
    End-to-end RAG answer:
    search_kb -> Ollama JSON mode -> Pydantic validation -> citation validation.
    """
    input_decision = filter_user_input(question)

    if not input_decision.allowed:
        return build_abstention_answer(
            reason=f"Input rejected by guardrail: {input_decision.reason}",
            confidence=0.0,
            reasoning_trace=[
                "Checked the user input with the input guardrail.",
                f"Input rejected by guardrail: {input_decision.reason}",
                "Abstained before retrieval or generation.",
            ],
        )

    effective_question = input_decision.sanitized_question or question
    search_output = search_kb(query=effective_question, top_k=top_k)

    if search_output["error"]:
        return build_abstention_answer(
            reason=f"search_kb failed: {search_output['error']}",
            confidence=0.0,
        )

    chunks = search_output["results"]

    if not chunks:
        return build_abstention_answer(
            reason="No relevant chunks were retrieved.",
            confidence=0.0,
        )

    premise_decision = decide_legal_premise_abstention(
        question=effective_question,
        results=chunks,
    )

    if premise_decision.should_abstain:
        return build_abstention_answer(
            reason=premise_decision.reason or "The legal premise was not supported by the KB.",
            confidence=0.0,
        )

    retrieval_decision = decide_retrieval_abstention(
        results=chunks,
        min_top_score=min_top_score,
        require_trusted_source=True,
    )

    if retrieval_decision.should_abstain:
        return build_abstention_answer(
            reason=retrieval_decision.reason or "Retrieval confidence was too low.",
            confidence=retrieval_decision.confidence,
        )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": build_user_prompt(
                effective_question,
                sanitize_chunks_for_model(chunks),
            ),
        },
    ]

    try:
        raw_content = ollama_chat_json(
            messages=messages,
            config=config,
        )
    except OllamaClientError as exc:
        return build_abstention_answer(
            reason=f"RAG LLM unavailable: {exc}",
            confidence=0.0,
        )

    try:
        parsed = parse_json_output(raw_content)
    except JSONDecodeError as exc:
        return build_abstention_answer(
            reason=f"RAG LLM returned invalid JSON: {exc}",
            confidence=0.0,
        )

    try:
        answer = RAGAnswer.model_validate(parsed)
    except ValidationError as exc:
        return build_abstention_answer(
            reason=f"RAG LLM output did not match schema: {exc}",
            confidence=0.0,
        )

    answer, citation_errors = validate_citations_against_chunks(answer, chunks)

    if citation_errors and not answer.abstained and not answer.citations:
        return build_abstention_answer(
            reason="Citation validation failed: " + "; ".join(citation_errors),
            confidence=0.0,
        )

    output_decision = validate_answer_output(
        answer=answer,
        retrieved_chunks=chunks,
        require_citations=True,
        require_trusted_citation=True,
    )

    if not output_decision.passed:
        return build_abstention_answer(
            reason="Output rejected by guardrail: " + "; ".join(output_decision.errors),
            confidence=0.0,
        )

    penalty_tier_decision = validate_ai_act_penalty_tier(
        question=effective_question,
        answer=answer,
    )

    if not penalty_tier_decision.passed:
        return build_abstention_answer(
            reason=(
                "Penalty-tier validation failed: "
                + "; ".join(penalty_tier_decision.errors)
            ),
            confidence=0.0,
        )

    arithmetic_decision = validate_answer_arithmetic(
        question=effective_question,
        answer=answer,
        tool_observations=[],
    )

    if not arithmetic_decision.passed:
        return build_abstention_answer(
            reason=(
                "Arithmetic validation failed: "
                + "; ".join(arithmetic_decision.errors)
            ),
            confidence=0.0,
        )

    return answer
