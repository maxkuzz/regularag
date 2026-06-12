from functools import lru_cache
from typing import Any

from transformers import AutoTokenizer


DEFAULT_TOKENIZER_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=4)
def get_tokenizer(tokenizer_name: str):
    return AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)


def split_text_into_token_chunks(
    text: str,
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME,
    chunk_size_tokens: int = 384,
    chunk_overlap_tokens: int = 96,
) -> list[str]:
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")

    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens must be non-negative")

    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")

    text = text.strip()

    if not text:
        return []

    tokenizer = get_tokenizer(tokenizer_name)

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    chunks = []
    step = chunk_size_tokens - chunk_overlap_tokens

    start_token = 0

    while start_token < len(input_ids):
        end_token = min(start_token + chunk_size_tokens, len(input_ids))

        char_start = offsets[start_token][0]
        char_end = offsets[end_token - 1][1]

        chunk_text = text[char_start:char_end].strip()

        if chunk_text:
            chunks.append(chunk_text)

        start_token += step

    return chunks


def build_chunks_for_document(
    document: dict[str, Any],
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME,
    chunk_size_tokens: int = 384,
    chunk_overlap_tokens: int = 96,
) -> list[dict[str, Any]]:
    text_chunks = split_text_into_token_chunks(
        document["text"],
        tokenizer_name=tokenizer_name,
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
    )

    chunks = []

    for i, chunk_text in enumerate(text_chunks):
        chunk_id = f"{document['doc_id']}_chunk_{i:04d}"

        chunk = {
            "chunk_id": chunk_id,
            "doc_id": document["doc_id"],
            "title": document["title"],
            "source_type": document["source_type"],
            "source_url": document.get("source_url"),
            "local_path": document["local_path"],
            "trusted": document.get("trusted", False),
            "status": document.get("status"),
            "classification": document.get("classification", "public"),
            "allowed_roles": document.get("allowed_roles", []),
            "chunk_index": i,
            "chunk_size_tokens": chunk_size_tokens,
            "chunk_overlap_tokens": chunk_overlap_tokens,
            "tokenizer_name": tokenizer_name,
            "text": chunk_text,
            "char_count": len(chunk_text),
        }

        chunks.append(chunk)

    return chunks
