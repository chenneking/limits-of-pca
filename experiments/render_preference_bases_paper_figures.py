from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
CHECKPOINT = ARTIFACTS / "adaptation/gemma"
OUTPUT = ROOT / "output" / "figures"
PALETTE = ["#315A7D", "#C96A3D", "#3C8D7D", "#C6A13B"]
SPILLOVER_CMAP = LinearSegmentedColormap.from_list(
    "blue_cream_terracotta",
    ["#24527A", "#8FB8D0", "#F5F2EA", "#E4A276", "#A84432"],
)
FACTORS = ["Factual", "Instruction", "Completeness", "Concision", "Formatting"]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure: plt.Figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        (OUTPUT / name).with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def style(axis: plt.Axes) -> None:
    axis.grid(axis="y", alpha=0.25)
    axis.xaxis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)


def adaptation_gains() -> None:
    gemma = load(CHECKPOINT / "drm_audit.json")
    llama = load(ARTIFACTS / "adaptation/llama/drm_audit.json")
    models = [
        ("Gemma-2B", gemma),
        ("Llama3-8B", llama),
    ]
    model_colors = {"Gemma-2B": PALETTE[0], "Llama3-8B": PALETTE[1]}
    figure, axis = plt.subplots(figsize=(4.25, 3.15))
    y = np.arange(len(models))[::-1]
    for row, (model, results) in zip(y, models):
        color = model_colors[model]
        points = {
            benchmark: results[benchmark]["strict_heldout"]["paired_difference"] * 100
            for benchmark in ["rewardbench", "rpr"]
        }
        intervals = {
            benchmark: np.array(
                results[benchmark]["strict_heldout"]["paired_difference_ci95"]
            )
            * 100
            for benchmark in ["rewardbench", "rpr"]
        }
        axis.plot(
            [points["rewardbench"], points["rpr"]],
            [row, row],
            color=color,
            alpha=0.45,
            linewidth=2,
            zorder=1,
        )
        for benchmark, marker in [
            ("rpr", "o"),
            ("rewardbench", "^"),
        ]:
            point = points[benchmark]
            interval = intervals[benchmark]
            axis.errorbar(
                point,
                row,
                xerr=np.array([[point - interval[0]], [interval[1] - point]]),
                fmt=marker,
                color=color,
                capsize=3,
                linewidth=1.2,
                markersize=8,
                zorder=3,
            )
            axis.text(point, row - 0.16, f"{point:+.1f}", ha="center", va="top", fontsize=9)
        difference = points["rpr"] - points["rewardbench"]
        midpoint = (points["rpr"] + points["rewardbench"]) / 2
        axis.text(
            midpoint,
            row + 0.14,
            f"Δ {difference:.1f} pp",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=color,
        )
    axis.axvline(0, color="#59636c", linestyle="--", linewidth=1)
    axis.set_yticks(y, [item[0] for item in models])
    axis.set_xlabel("DRM minus matched-random accuracy (points)")
    axis.set_xlim(-0.4, 9.5)
    axis.set_ylim(-0.45, 1.45)
    axis.legend(
        handles=[
            Line2D([], [], color="#59636C", marker="^", linestyle="none", label="RewardBench"),
            Line2D(
                [],
                [],
                color="#59636C",
                marker="o",
                linestyle="none",
                label="Reasonable Preference Reversal",
            ),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        fontsize=8.5,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    style(axis)
    axis.yaxis.grid(False)
    figure.tight_layout()
    save(figure, "adaptation-gains.png")


def identifiability() -> None:
    synthetic = load(
        ARTIFACTS / "factor-recovery/independent/synthetic_identifiability.json"
    )["summary"]
    profiles = ["equal", "mild", "separated"]
    methods = ["pca_axis_recovery", "supervised_axis_recovery", "intervention_axis_recovery"]
    labels = ["PCA", "25 labels", "25 interventions"]
    x = np.arange(len(profiles))
    width = 0.24
    figure, axis = plt.subplots(figsize=(4.7, 3.5))
    for index, (method, label) in enumerate(zip(methods, labels)):
        means = [synthetic[profile][method]["mean"] for profile in profiles]
        errors = [synthetic[profile][method]["std"] for profile in profiles]
        axis.bar(
            x + (index - 1) * width,
            means,
            width,
            yerr=errors,
            label=label,
            color=PALETTE[index],
            capsize=4,
            error_kw={"elinewidth": 1.6, "capthick": 1.6, "ecolor": "#27323b"},
        )
    axis.set_xticks(x, ["Equal variance", "Mild separation", "Clear separation"], fontsize=10)
    axis.set_ylim(0.6, 1.0)
    axis.set_ylabel("Matched ground-truth axis cosine", fontsize=11)
    axis.tick_params(axis="y", labelsize=10)
    axis.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        fontsize=10,
    )
    style(axis)
    figure.tight_layout()
    save(figure, "identifiability-synthetic.png")


def head_selection() -> None:
    result = load(ARTIFACTS / "head-selection/head_count_sweep.json")
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.99), sharey=True)
    for axis, benchmark, title in zip(axes, ["rewardbench", "rpr"], ["RewardBench", "RPR"]):
        rows = result[benchmark]
        heads = [row["heads"] for row in rows]
        axis.plot(
            heads,
            [row["drm_same_test_max"] for row in rows],
            marker="o",
            color=PALETTE[0],
            label="Same-test maximum",
        )
        axis.plot(
            heads,
            [row["drm_split_selected"] for row in rows],
            marker="s",
            color=PALETTE[1],
            label="Split-selected",
        )
        axis.plot(
            heads,
            [row["random_split_selected"] for row in rows],
            marker="^",
            color=PALETTE[2],
            label="Random split-selected",
        )
        axis.set_xscale("log", base=2)
        axis.set_xticks(heads, [str(value) for value in heads], fontsize=8)
        axis.set_title(title)
        axis.set_xlabel("Signed heads inspected")
        style(axis)
    axes[0].set_ylabel("Preference accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save(figure, "head-selection.png")


def pku_supervision() -> None:
    result = load(ARTIFACTS / "label-conflicts/low_supervision_pku.json")
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.99))
    for index, method in enumerate(["raw", "pca50", "random50"]):
        rows = result["summary"][method]
        budgets = [row["budget"] for row in rows]
        axes[0].plot(
            budgets,
            [row["macro_accuracy_mean"] for row in rows],
            marker="o",
            color=PALETTE[index],
            label={"raw": "Raw hidden", "pca50": "PCA-50", "random50": "Random-50"}[method],
        )
        axes[1].plot(
            budgets,
            [row["joint_conflict_accuracy_mean"] for row in rows],
            marker="o",
            color=PALETTE[index],
        )
    axes[0].axhline(result["baselines"]["scalar_macro"], color="#59636c", linestyle="--")
    axes[0].text(430, result["baselines"]["scalar_macro"] + 0.005, "scalar RM", va="center", fontsize=8)
    axes[1].axhline(0.25, color="#59636c", linestyle="--")
    axes[1].text(520, 0.257, "chance", va="center", fontsize=8)
    for axis, title in zip(axes, ["All PKU pairs", "Helpfulness-safety conflicts"]):
        axis.set_xscale("log")
        axis.set_xticks([5, 10, 25, 50, 100, 250, 1000], ["5", "10", "25", "50", "100", "250", "1k"], fontsize=8)
        axis.set_xlabel("Labels per objective")
        axis.set_title(title)
        style(axis)
    axes[0].set_ylim(0.48, 0.74)
    axes[1].set_ylim(0.15, 0.36)
    axes[0].set_ylabel("Preference accuracy")
    axes[1].set_ylabel("Joint accuracy")
    figure.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save(figure, "pku-low-supervision.png")


def exact_interventions(result_path: Path, output_name: str) -> None:
    result = load(result_path)
    matrices = [
        np.array(result["spillover"]["gemma"]["target_normalized"]),
        np.array(result["spillover"]["offsetbias"]["target_normalized"]),
    ]
    save(render_spillover(matrices), output_name)


def render_spillover(matrices: list[np.ndarray]) -> plt.Figure:
    titles = ["Gemma-2B DRM", "Llama3-8B DRM"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for axis, matrix, title in zip(axes, matrices, titles):
        image = axis.imshow(matrix, cmap=SPILLOVER_CMAP, vmin=-1.2, vmax=1.2)
        axis.set_title(title)
        axis.set_xticks(np.arange(5), FACTORS, rotation=32, ha="right", fontsize=8)
        axis.set_yticks(np.arange(5), FACTORS, fontsize=8)
        axis.set_xlabel("Predicted response")
        axis.set_ylabel("Targeted edit")
        axis.grid(False)
        for row in range(5):
            for column in range(5):
                value = matrix[row, column]
                rgba = SPILLOVER_CMAP(np.clip((value + 1.2) / 2.4, 0, 1))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if luminance < 0.52 else "#17222c",
                )
    colorbar = figure.colorbar(image, ax=axes, shrink=0.83, pad=0.03)
    colorbar.set_label("Effect relative to target", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)
    return figure


def main() -> None:
    adaptation_gains()
    identifiability()
    head_selection()
    pku_supervision()
    exact_interventions(
        ARTIFACTS / "targeted-edits/sonnet/intervention_controls.json",
        "exact-intervention-spillover.pdf",
    )
    exact_interventions(
        ARTIFACTS / "targeted-edits/opus/intervention_controls.json",
        "opus-intervention-spillover.pdf",
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
