import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"

documents = []

with path.open("r", encoding="utf-8") as f:
    for line in f:
        documents.append(json.loads(line))

print(f"Documents: {len(documents)}")
print(f"Path: {path}")
print()

for doc in documents:
    print(
        doc["doc_id"],
        "|",
        doc["source_type"],
        "| chars:",
        doc["char_count"],
        "| trusted:",
        doc["trusted"],
    )