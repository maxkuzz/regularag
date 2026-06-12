import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_script(script_name: str) -> None:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / script_name),
    ]
    print(f"Running: {' '.join(command)}")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    run_script("build_bm25_index.py")
    run_script("build_faiss_index.py")


if __name__ == "__main__":
    main()
