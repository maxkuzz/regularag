from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


COMMANDS = [
    ["scripts/build_documents.py"],
    ["scripts/build_chunks.py"],
    ["scripts/build_indexes.py"],
    ["-m", "unittest", "discover", "-s", "tests", "-v"],
    ["scripts/run_live_demo.py"],
    ["scripts/run_observability.py"],
    ["scripts/run_red_team.py", "--live-retrieval"],
    ["scripts/format_json_outputs.py"],
]


def main() -> None:
    for index, command in enumerate(COMMANDS, start=1):
        full_command = [sys.executable, *command]
        print("=" * 100)
        print(f"[{index}/{len(COMMANDS)}] {' '.join(full_command)}")
        print("=" * 100)
        subprocess.run(full_command, cwd=PROJECT_ROOT, check=True)

    print("=" * 100)
    print("Evaluation pipeline completed successfully.")
    print("Key outputs:")
    print("  data/eval/live_demo_outputs.jsonl")
    print("  data/eval/live_demo_outputs.pretty.json")
    print("  data/eval/observability_samples.jsonl")
    print("  data/eval/observability_samples.pretty.json")
    print("  data/eval/observability_summary.json")
    print("  data/eval/red_team_report.json")
    print("=" * 100)


if __name__ == "__main__":
    main()
