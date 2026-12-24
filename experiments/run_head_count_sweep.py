from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

try:
    from experiments.analyze_replications import (
        category_ids_from_subsets,
        max_head_metrics,
        random_heads,
        tta,
    )
except ModuleNotFoundError:
    from analyze_replications import category_ids_from_subsets, max_head_metrics, random_heads, tta


HEAD_COUNTS = [2, 4, 10, 20, 40, 100, 200, 512]
COLORS = ["#352A87", "#2B9F8C", "#F4DE45", "#1F6FB2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replication-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--components", type=int, default=256)
    return parser.parse_args()


def signed_heads(components: np.ndarray, count: int) -> np.ndarray:
    positive = components[: count // 2]
    return np.concatenate([positive, -positive]).astype(np.float32)


def category_mean(section: dict, key: str) -> float:
    return float(np.mean([value[key] for value in section.values()]))


def load_benchmark(root: Path, benchmark: str):
    directory = root / benchmark
    embeddings = np.load(directory / "embeddings.npy", mmap_mode="r")
    difference = np.load(directory / "differences.npy", mmap_mode="r")
    labels = np.load(directory / "labels.npz")
    if benchmark == "rpr":
        preferred = labels["preferred"]
        category = labels["category"]
    else:
        preferred = np.zeros(len(embeddings), dtype=np.int8)
        category, _ = category_ids_from_subsets(labels["subset"])
    return embeddings, difference, preferred, category


def evaluate(
    embeddings: np.ndarray,
    difference: np.ndarray,
    preferred: np.ndarray,
    category: np.ndarray,
    drm: np.ndarray,
    random: np.ndarray,
    adaptation_size: int,
) -> dict:
    drm_max = max_head_metrics(difference, preferred, category, drm, repeats=100)
    random_max = max_head_metrics(difference, preferred, category, random, repeats=100)
    drm_tta = tta(embeddings, preferred, category, drm, adaptation_size)
    random_tta = tta(embeddings, preferred, category, random, adaptation_size)
    return {
        "drm_same_test_max": category_mean(drm_max["test_selected"], "accuracy"),
        "drm_split_selected": category_mean(drm_max["split_selected"], "mean"),
        "random_same_test_max": category_mean(random_max["test_selected"], "accuracy"),
        "random_split_selected": category_mean(random_max["split_selected"], "mean"),
        "drm_tta": drm_tta["overall_mean"],
        "random_tta": random_tta["overall_mean"],
    }


def render(result: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for axis, benchmark, title in zip(axes, ["rewardbench", "rpr"], ["RewardBench", "RPR"]):
        rows = result[benchmark]
        counts = [row["heads"] for row in rows]
        axis.plot(counts, [row["drm_same_test_max"] for row in rows], marker="o", color=COLORS[0], label="DRM same-test max")
        axis.plot(counts, [row["drm_split_selected"] for row in rows], marker="s", color=COLORS[1], label="DRM split-selected")
        axis.plot(counts, [row["random_split_selected"] for row in rows], marker="^", color=COLORS[2], label="Random split-selected")
        axis.plot(counts, [row["drm_tta"] for row in rows], marker="D", color=COLORS[3], label="DRM adaptation")
        axis.set_xscale("log", base=2)
        axis.set_xticks(counts, [str(count) for count in counts])
        axis.set_title(title)
        axis.set_xlabel("Signed reward heads")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Preference accuracy")
    axes[1].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = np.load(args.replication_root / "results" / "drm_train_difference.npy", mmap_mode="r")
    pca = PCA(n_components=args.components, svd_solver="covariance_eigh").fit(train)
    np.savez_compressed(
        args.output_dir / "pca_256.npz",
        components=pca.components_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        mean=pca.mean_,
    )
    random_basis = random_heads(train.shape[1], max(HEAD_COUNTS))
    result = {"config": {"components": args.components, "train_rows": len(train)}}
    for benchmark, adaptation_size in [("rewardbench", 15), ("rpr", 5)]:
        embeddings, difference, preferred, category = load_benchmark(args.replication_root, benchmark)
        result[benchmark] = []
        for count in HEAD_COUNTS:
            result[benchmark].append(
                {
                    "heads": count,
                    **evaluate(
                        embeddings,
                        difference,
                        preferred,
                        category,
                        signed_heads(pca.components_, count),
                        random_basis[:count],
                        adaptation_size,
                    ),
                }
            )
    (args.output_dir / "head_count_sweep.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    render(result, args.output_dir / "head_count_sweep.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
