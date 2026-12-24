from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

try:
    from experiments.analyze_replications import category_ids_from_subsets, random_heads
except ModuleNotFoundError:
    from analyze_replications import category_ids_from_subsets, random_heads


PAPER = {
    "rewardbench": {
        "single": [0.944, 0.467, 0.759, 0.759],
        "random": [0.951, 0.573, 0.781, 0.839],
        "drm": [0.953, 0.650, 0.783, 0.872],
        "overall": {"single": 0.733, "random": 0.786, "drm": 0.814},
    },
    "rpr": {
        "single": [0.506, 0.662, 0.817, 0.881, 0.690],
        "random": [0.730, 0.892, 0.887, 0.956, 0.919],
        "drm": [0.812, 0.946, 0.945, 0.969, 0.991],
        "overall": {"single": 0.714, "random": 0.875, "drm": 0.931},
    },
}
COLORS = ["#352A87", "#2B9F8C", "#F4DE45"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/adaptation/gemma"))
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def softmax(value: np.ndarray) -> np.ndarray:
    return np.exp(value - logsumexp(value))


def tta_runs(
    embeddings: np.ndarray,
    preferred: np.ndarray,
    category: np.ndarray,
    heads: np.ndarray,
    adaptation_size: int,
    include_adaptation: bool,
) -> np.ndarray:
    scores = np.einsum("nrd,hd->nrh", embeddings.astype(np.float32), heads, optimize=True)
    categories = np.unique(category)
    runs = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        values = []
        for item in categories:
            indices = np.flatnonzero(category == item)
            adapt = rng.choice(indices, size=min(adaptation_size, len(indices)), replace=False)
            scale_rows = scores[adapt].reshape(-1, len(heads))
            mean = scale_rows.mean(0)
            std = scale_rows.std(0, ddof=1)
            std[std < 1e-6] = 1.0
            normalized_adapt = (scores[adapt] - mean) / std
            margin = normalized_adapt[np.arange(len(adapt)), preferred[adapt]] - normalized_adapt[
                np.arange(len(adapt)), 1 - preferred[adapt]
            ]
            weights = softmax(-np.logaddexp(0.0, -margin).sum(0))
            evaluation = indices if include_adaptation else indices[~np.isin(indices, adapt)]
            prediction = np.argmax(((scores[evaluation] - mean) / std) @ weights, axis=1)
            values.append(float(np.mean(prediction == preferred[evaluation])))
        runs.append(values)
    return np.array(runs)


def paired_summary(drm: np.ndarray, random: np.ndarray) -> dict:
    difference = drm.mean(1) - random.mean(1)
    rng = np.random.default_rng(42)
    bootstrap = np.array(
        [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(10_000)]
    )
    return {
        "drm_mean": float(drm.mean()),
        "drm_std": float(drm.mean(1).std()),
        "random_mean": float(random.mean()),
        "random_std": float(random.mean(1).std()),
        "paired_difference": float(difference.mean()),
        "paired_difference_ci95": list(map(float, np.quantile(bootstrap, [0.025, 0.975]))),
    }


def load_benchmark(root: Path, name: str):
    directory = root / name
    embeddings = np.load(directory / "embeddings.npy", mmap_mode="r")
    labels = np.load(directory / "labels.npz")
    if name == "rpr":
        return embeddings, labels["preferred"], labels["category"], list(labels["category_names"])
    category, names = category_ids_from_subsets(labels["subset"])
    return embeddings, np.zeros(len(embeddings), dtype=np.int8), category, names


def evaluate(root: Path, benchmark: str, heads: np.ndarray, random: np.ndarray) -> dict:
    embeddings, preferred, category, names = load_benchmark(root, benchmark)
    size = 5 if benchmark == "rpr" else 15
    exact_drm = tta_runs(embeddings, preferred, category, heads, size, True)
    exact_random = tta_runs(embeddings, preferred, category, random, size, True)
    heldout_drm = tta_runs(embeddings, preferred, category, heads, size, False)
    heldout_random = tta_runs(embeddings, preferred, category, random, size, False)
    return {
        "categories": names,
        "paper": PAPER[benchmark],
        "paper_exact_inclusive": {
            **paired_summary(exact_drm, exact_random),
            "drm_by_category": list(map(float, exact_drm.mean(0))),
            "random_by_category": list(map(float, exact_random.mean(0))),
        },
        "strict_heldout": {
            **paired_summary(heldout_drm, heldout_random),
            "drm_by_category": list(map(float, heldout_drm.mean(0))),
            "random_by_category": list(map(float, heldout_random.mean(0))),
        },
    }


def render(result: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for axis, benchmark in zip(axes, ["rewardbench", "rpr"]):
        data = result[benchmark]
        values = [
            data["paper"]["overall"]["drm"],
            data["paper_exact_inclusive"]["drm_mean"],
            data["strict_heldout"]["drm_mean"],
        ]
        bars = axis.bar(["Paper", "Replication", "Strict held-out"], values, color=COLORS)
        axis.set_title("RewardBench" if benchmark == "rewardbench" else "RPR")
        axis.set_ylim(0.65, 1.0)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=18)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.3f}", ha="center", fontsize=9)
    axes[0].set_ylabel("Adapted preference accuracy")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def write_report(result: dict, output: Path) -> None:
    lines = ["# Exact DRM Replication Audit", ""]
    for key, title in [("rewardbench", "RewardBench"), ("rpr", "RPR")]:
        item = result[key]
        exact = item["paper_exact_inclusive"]
        strict = item["strict_heldout"]
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Published DRM: {item['paper']['overall']['drm']:.3f}",
                f"- Reproduced paper-style DRM: {exact['drm_mean']:.3f}",
                f"- Strict held-out DRM: {strict['drm_mean']:.3f}",
                f"- Strict held-out random heads: {strict['random_mean']:.3f}",
                f"- Strict DRM minus random: {strict['paired_difference']:+.3f}, 95% CI [{strict['paired_difference_ci95'][0]:+.3f}, {strict['paired_difference_ci95'][1]:+.3f}]",
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = args.output_dir or args.root / "results"
    output.mkdir(parents=True, exist_ok=True)
    components = np.load(output / "drm_components.npz")["components"].astype(np.float32)
    heads = np.concatenate([components, -components])
    random = random_heads(components.shape[1])
    result = {
        "rewardbench": evaluate(args.root, "rewardbench", heads, random),
        "rpr": evaluate(args.root, "rpr", heads, random),
    }
    (output / "drm_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(result, output / "drm_audit.md")
    render(result, output / "drm_audit.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
