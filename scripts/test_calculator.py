import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.tools.calculator import calculator


examples = [
    "120000000 * 0.07",
    "20000000 * 0.03",
    "35000000 - 8400000",
    "(35000000 - 8400000) / 35000000",
    "2 ** 10",
    "__import__('os').system('echo hacked')",
]

for expr in examples:
    print("=" * 80)
    print("expr:", expr)
    print(calculator(expr))