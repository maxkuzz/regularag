import json
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

chunks = []

with CHUNKS_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

print(f"Chunks: {len(chunks)}")
print(f"Path: {CHUNKS_PATH}")
print()

source_counter = Counter(chunk["source_type"] for chunk in chunks)
trusted_counter = Counter(chunk["trusted"] for chunk in chunks)
doc_counter = Counter(chunk["doc_id"] for chunk in chunks)

print("By source_type:")
for key, value in source_counter.items():
    print(f"  {key}: {value}")

print()
print("By trusted:")
for key, value in trusted_counter.items():
    print(f"  {key}: {value}")

print()
print("Top 10 documents by chunk count:")
for doc_id, count in doc_counter.most_common(10):
    print(f"  {doc_id}: {count}")

print()
print("First chunk example:")
first = chunks[0]
print("chunk_id:", first["chunk_id"])
print("doc_id:", first["doc_id"])
print("title:", first["title"])
print("char_count:", first["char_count"])
print("chunk_size_tokens:", first["chunk_size_tokens"])
print("chunk_overlap_tokens:", first["chunk_overlap_tokens"])
print()
print(first["text"][:1000])