from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


FACTORS = [
    "factual_correctness",
    "instruction_following",
    "completeness",
    "concision",
    "formatting",
]
LABELS = ["Factual", "Instruction", "Completeness", "Concision", "Formatting"]
BACKBONES = ["gemma", "offsetbias"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sonnet-result", type=Path, required=True)
    parser.add_argument("--opus-result", type=Path, required=True)
    parser.add_argument("--sonnet-predictions", type=Path, required=True)
    parser.add_argument("--opus-predictions", type=Path, required=True)
    parser.add_argument("--sonnet-rewrites", type=Path, required=True)
    parser.add_argument("--opus-metadata", type=Path, required=True)
    parser.add_argument("--threshold-summary", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-plot", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def paired_interval(
    first: np.ndarray,
    second: np.ndarray,
    prompts: np.ndarray,
    repetitions: int,
    seed: int,
) -> list[float]:
    unique, inverse = np.unique(prompts, return_inverse=True)
    groups = [np.flatnonzero(inverse == index) for index in range(len(unique))]
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    for repetition in range(repetitions):
        selected = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[index] for index in selected])
        samples[repetition] = second[rows].mean() - first[rows].mean()
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def selectivity(effects: np.ndarray, rows: np.ndarray, expected: np.ndarray, factor_index: int) -> float:
    oriented = effects[rows] * expected[rows, None]
    other = [index for index in range(len(FACTORS)) if index != factor_index]
    target = np.median(np.abs(oriented[:, factor_index]))
    off_target = np.mean(np.abs(oriented[:, other]))
    return float(target / max(off_target, 1e-12))


def spillover_matrix(
    effects: np.ndarray,
    test: np.ndarray,
    factors: np.ndarray,
    expected: np.ndarray,
) -> np.ndarray:
    raw = np.empty((len(FACTORS), len(FACTORS)))
    for factor_index, factor in enumerate(FACTORS):
        rows = test & (factors == factor)
        raw[factor_index] = np.mean(effects[rows] * expected[rows, None], axis=0)
    diagonal = np.diag(raw)
    return raw / np.where(np.abs(diagonal) < 1e-12, 1.0, diagonal)[:, None]


def main() -> None:
    args = parse_args()
    sonnet_result = json.loads(args.sonnet_result.read_text(encoding="utf-8"))
    opus_result = json.loads(args.opus_result.read_text(encoding="utf-8"))
    sonnet_predictions = np.load(args.sonnet_predictions)
    opus_predictions = np.load(args.opus_predictions)
    sonnet_rows = load_jsonl(args.sonnet_rewrites)
    opus_rows = load_jsonl(args.opus_metadata)
    sonnet_index = {row["request_id"]: index for index, row in enumerate(sonnet_rows)}
    opus_index = {row["request_id"]: index for index, row in enumerate(opus_rows)}
    common = sorted(sonnet_index.keys() & opus_index.keys())
    first_indices = np.array([sonnet_index[request_id] for request_id in common])
    second_indices = np.array([opus_index[request_id] for request_id in common])
    common_test = sonnet_predictions["test"][first_indices].astype(bool)

    comparison: dict[str, object] = {
        "paired_rows": len(common),
        "paired_test_rows": int(common_test.sum()),
        "excluded_opus_refusals": 2_000 - len(common),
        "independent_split_pass_counts": {
            "sonnet": sonnet_result["test"]["pass_count"],
            "opus": opus_result["test"]["pass_count"],
        },
        "backbones": {},
    }
    for backbone_index, backbone in enumerate(BACKBONES):
        first_effects = sonnet_predictions[backbone][first_indices]
        second_effects = opus_predictions[backbone][second_indices]
        factors = opus_predictions["factors"][second_indices]
        expected_all = opus_predictions["expected"][second_indices]
        factor_results = {}
        for factor_index, factor in enumerate(FACTORS):
            rows = common_test & (factors == factor)
            expected = expected_all[rows]
            first_target = first_effects[rows, factor_index] * expected
            second_target = second_effects[rows, factor_index] * expected
            first_correct = first_target > 0
            second_correct = second_target > 0
            prompts = opus_predictions["prompts"][second_indices][rows]
            factor_results[factor] = {
                "rows": int(rows.sum()),
                "sonnet_accuracy": float(first_correct.mean()),
                "opus_accuracy": float(second_correct.mean()),
                "opus_minus_sonnet_accuracy": float(second_correct.mean() - first_correct.mean()),
                "accuracy_difference_ci95": paired_interval(
                    first_correct,
                    second_correct,
                    prompts,
                    args.bootstrap,
                    args.seed + backbone_index * 100 + factor_index,
                ),
                "direction_agreement": float((first_correct == second_correct).mean()),
                "target_effect_correlation": correlation(first_target, second_target),
                "sonnet_selectivity": selectivity(
                    first_effects, rows, expected_all, factor_index
                ),
                "opus_selectivity": selectivity(
                    second_effects, rows, expected_all, factor_index
                ),
            }
        first_matrix = spillover_matrix(first_effects, common_test, factors, expected_all)
        second_matrix = spillover_matrix(second_effects, common_test, factors, expected_all)
        off_diagonal = ~np.eye(len(FACTORS), dtype=bool)
        comparison["backbones"][backbone] = {
            "factors": factor_results,
            "spillover_matrix_correlation": correlation(first_matrix.ravel(), second_matrix.ravel()),
            "off_diagonal_spillover_correlation": correlation(
                first_matrix[off_diagonal], second_matrix[off_diagonal]
            ),
            "mean_absolute_matrix_difference": float(np.mean(np.abs(first_matrix - second_matrix))),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    model_colors = {"gemma": "#315A7D", "offsetbias": "#C96A3D"}
    panel_count = 3 if args.threshold_summary else 2
    figure, axes = plt.subplots(1, panel_count, figsize=(12.2 if panel_count == 3 else 10.2, 3.7))
    axes[1].sharey(axes[0])
    x = np.arange(len(FACTORS))
    width = 0.34
    for axis, backbone, title in zip(axes, BACKBONES, ["Gemma-2B", "Llama3-8B"]):
        color = model_colors[backbone]
        factors = comparison["backbones"][backbone]["factors"]
        sonnet = [factors[factor]["sonnet_selectivity"] for factor in FACTORS]
        opus = [factors[factor]["opus_selectivity"] for factor in FACTORS]
        axis.bar(x - width / 2, sonnet, width, color=color)
        axis.bar(
            x + width / 2,
            opus,
            width,
            facecolor="white",
            edgecolor=color,
            linewidth=1.4,
            hatch="//",
        )
        axis.axhline(2.0, color="#5B6573", linestyle="--", linewidth=1.2)
        axis.set_title(title)
        axis.set_xticks(x, LABELS, rotation=24, ha="right")
        axis.grid(axis="y", alpha=0.27)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Calibrated selectivity")
    axes[1].tick_params(labelleft=False)
    if args.threshold_summary:
        threshold_summary = json.loads(args.threshold_summary.read_text(encoding="utf-8"))
        thresholds = [row["threshold"] for row in threshold_summary["threshold_sweep"]]
        counts = [row["pass_count"] for row in threshold_summary["threshold_sweep"]]
        axes[2].step(thresholds, counts, where="post", color="#5B6573", linewidth=2)
        axes[2].axvline(2.0, color="#5B6573", linestyle="--", linewidth=1.2)
        axes[2].set_xlim(1.0, 3.0)
        axes[2].set_ylim(-0.15, 5.15)
        axes[2].set_yticks(range(6))
        axes[2].set_xlabel("Selectivity threshold")
        axes[2].set_ylabel("Factors passing")
        axes[2].set_title("Threshold sensitivity")
        axes[2].grid(axis="y", alpha=0.27)
        axes[2].spines[["top", "right"]].set_visible(False)
    figure.legend(
        handles=[
            Patch(facecolor="#5B6573", label="Sonnet 5"),
            Patch(facecolor="white", edgecolor="#5B6573", hatch="//", label="Opus 4.8"),
            Line2D([], [], color="#5B6573", linestyle="--", label="Frozen threshold"),
        ],
        frameon=False,
        ncol=3,
        loc="upper center",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    args.output_plot.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_plot, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
