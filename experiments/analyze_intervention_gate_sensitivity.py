from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FACTORS = [
    "factual_correctness",
    "instruction_following",
    "completeness",
    "concision",
    "formatting",
]
LABELS = ["Factual", "Instruction", "Completeness", "Concision", "Formatting"]
COLORS = {"gemma": "#315A7D", "offset": "#C96A3D"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def nonselectivity_gates(values: dict) -> bool:
    return (
        values["gemma_accuracy"] >= 0.70
        and values["offset_accuracy"] >= 0.70
        and values["gemma_accuracy_ci"][0] > 0.60
        and values["offset_accuracy_ci"][0] > 0.60
        and values["cross_backbone_agreement"] >= 0.70
    )


def passes(values: dict, threshold: float) -> bool:
    return (
        nonselectivity_gates(values)
        and values["gemma_selectivity"]["mean_selectivity"] >= threshold
        and values["offset_selectivity"]["mean_selectivity"] >= threshold
    )


def summarize(result: dict) -> dict:
    factors = result["test"]["factors"]
    thresholds = np.linspace(1.0, 3.0, 41)
    sweep = [
        {
            "threshold": float(threshold),
            "pass_count": sum(passes(factors[factor], float(threshold)) for factor in FACTORS),
            "passing_factors": [
                factor for factor in FACTORS if passes(factors[factor], float(threshold))
            ],
        }
        for threshold in thresholds
    ]
    continuous = {}
    for factor in FACTORS:
        values = factors[factor]
        continuous[factor] = {
            "gemma_accuracy": values["gemma_accuracy"],
            "gemma_accuracy_ci95": values["gemma_accuracy_ci"],
            "llama_accuracy": values["offset_accuracy"],
            "llama_accuracy_ci95": values["offset_accuracy_ci"],
            "gemma_selectivity": values["gemma_selectivity"]["mean_selectivity"],
            "gemma_selectivity_ci95": values["gemma_selectivity_ci"]["mean_selectivity"],
            "llama_selectivity": values["offset_selectivity"]["mean_selectivity"],
            "llama_selectivity_ci95": values["offset_selectivity_ci"]["mean_selectivity"],
            "cross_backbone_agreement": values["cross_backbone_agreement"],
            "passes_nonselectivity_gates": nonselectivity_gates(values),
        }
    return {
        "selectivity_definition": "median absolute target effect / mean absolute off-target effect",
        "continuous": continuous,
        "threshold_sweep": sweep,
    }


def asymmetric_error(point: np.ndarray, interval: np.ndarray) -> np.ndarray:
    return np.vstack([point - interval[:, 0], interval[:, 1] - point])


def render(summary: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    x = np.arange(len(FACTORS))
    width = 0.16
    for position, (key, label) in enumerate([("gemma", "Gemma-2B"), ("llama", "Llama3-8B")]):
        points = np.array(
            [summary["continuous"][factor][f"{key}_selectivity"] for factor in FACTORS]
        )
        intervals = np.array(
            [summary["continuous"][factor][f"{key}_selectivity_ci95"] for factor in FACTORS]
        )
        offset = (-0.5 if position == 0 else 0.5) * width
        axes[0].errorbar(
            x + offset,
            points,
            yerr=asymmetric_error(points, intervals),
            fmt="o",
            color=COLORS["gemma" if key == "gemma" else "offset"],
            capsize=3,
            linewidth=1.4,
            markersize=5,
            label=label,
        )
    axes[0].axhline(2.0, color="#59636C", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, LABELS, rotation=25, ha="right")
    axes[0].set_ylabel("Calibrated selectivity")
    axes[0].set_title("Continuous estimates with 95% intervals")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].spines[["top", "right"]].set_visible(False)

    thresholds = [row["threshold"] for row in summary["threshold_sweep"]]
    counts = [row["pass_count"] for row in summary["threshold_sweep"]]
    axes[1].step(thresholds, counts, where="post", color="#315A7D", linewidth=2)
    axes[1].axvline(2.0, color="#59636C", linestyle="--", linewidth=1)
    axes[1].set_xlim(1.0, 3.0)
    axes[1].set_ylim(-0.15, 5.15)
    axes[1].set_yticks(range(6))
    axes[1].set_xlabel("Selectivity threshold")
    axes[1].set_ylabel("Factors passing all gates")
    axes[1].set_title("Threshold sensitivity")
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = json.loads(args.input.read_text(encoding="utf-8"))
    summary = summarize(result)
    (args.output_dir / "intervention_gate_sensitivity.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    render(summary, args.output_dir / "intervention_gate_sensitivity.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
