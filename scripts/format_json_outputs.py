from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAIRS = [
    (
        PROJECT_ROOT / "data" / "eval" / "live_demo_outputs.jsonl",
        PROJECT_ROOT / "data" / "eval" / "live_demo_outputs.pretty.json",
    ),
    (
        PROJECT_ROOT / "data" / "eval" / "observability_samples.jsonl",
        PROJECT_ROOT / "data" / "eval" / "observability_samples.pretty.json",
    ),
]


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    for source, target in PAIRS:
        if not source.exists():
            print(f"Skipped missing file: {source}")
            continue

        rows = load_jsonl(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, indent=2)
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
