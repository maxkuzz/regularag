from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEVEL1_SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "summary_level1_full.json"
ABLATION_SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "ablation_summary_full.json"
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_system_summary() -> dict[str, dict]:
    level1 = load_json(LEVEL1_SUMMARY_PATH)
    ablation = load_json(ABLATION_SUMMARY_PATH)

    systems = dict(level1["systems"])
    systems.setdefault("S3", ablation["variants"]["Plny system"])
    return systems


def save_system_quality_figure() -> None:
    systems = build_system_summary()
    labels = ["S0", "S1", "S2", "S3"]
    metrics = [
        ("Groundedness", "groundedness"),
        ("Relevance", "relevance"),
        ("Citation corr.", "citation_correctness"),
        ("Completeness", "answer_completeness"),
    ]

    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.2, 4.8))

    for index, (metric_label, metric_key) in enumerate(metrics):
        values = [
            systems[system]["judge"][metric_key]
            for system in labels
        ]
        ax.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=metric_label,
        )

    ax.set_title("Main system comparison: judge-based quality metrics")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "system_quality_metrics.pdf")
    plt.close(fig)


def composite_quality(system: dict) -> float:
    judge = system["judge"]
    return float(
        np.mean(
            [
                judge["groundedness"],
                judge["relevance"],
                judge["citation_correctness"],
                judge["answer_completeness"],
            ]
        )
    )


def pareto_frontier(points: list[dict]) -> list[dict]:
    frontier = []

    for candidate in sorted(points, key=lambda item: item["cost"]):
        dominated = any(
            other["cost"] <= candidate["cost"]
            and other["quality"] >= candidate["quality"]
            and (
                other["cost"] < candidate["cost"]
                or other["quality"] > candidate["quality"]
            )
            for other in points
        )

        if not dominated:
            frontier.append(candidate)

    return frontier


def save_quality_cost_pareto_figure() -> None:
    systems = build_system_summary()
    labels = ["S0", "S1", "S2", "S3"]
    points = [
        {
            "label": label,
            "quality": composite_quality(systems[label]),
            "cost": systems[label]["average_total_tokens"],
        }
        for label in labels
    ]
    frontier = pareto_frontier(points)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for point in points:
        color = "#54a24b" if point["label"] == "S2" else "#4c78a8"
        ax.scatter(point["cost"], point["quality"], s=85, color=color, zorder=3)
        ax.annotate(
            point["label"],
            (point["cost"], point["quality"]),
            xytext=(6, 5),
            textcoords="offset points",
        )

    if frontier:
        ax.plot(
            [point["cost"] for point in frontier],
            [point["quality"] for point in frontier],
            linestyle="--",
            linewidth=1.8,
            color="#f58518",
            label="Pareto frontier",
            zorder=2,
        )

    ax.set_title("Pareto frontier: quality vs. cost per question")
    ax.set_xlabel("Average answer-pipeline tokens per question")
    ax.set_ylabel("Composite quality score")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quality_cost_pareto.pdf")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_system_quality_figure()
    save_quality_cost_pareto_figure()
    print(f"Saved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
