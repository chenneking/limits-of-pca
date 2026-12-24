from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from numpy.lib.format import open_memmap
from scipy.special import logsumexp
from sklearn.decomposition import PCA

try:
    from experiments.analyze_replications import category_ids_from_subsets
except ModuleNotFoundError:
    from analyze_replications import category_ids_from_subsets


BACKBONES = ["gemma", "llama"]
BENCHMARKS = ["rewardbench", "rpr"]
COLORS = ["#315A7D", "#6E8191", "#C96A3D", "#D59A79"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemma-root", type=Path, required=True)
    parser.add_argument("--llama-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--support-seeds", type=int, default=100)
    parser.add_argument("--rotations", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--components", type=int, default=50)
    parser.add_argument("--pca-seed", type=int, default=42)
    return parser.parse_args()


def canonical_hash(value: object) -> bytes:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).digest()


def load_or_create_content_signs(path: Path, expected_rows: int) -> np.ndarray:
    if path.exists():
        signs = np.load(path)
        if len(signs) != expected_rows:
            raise ValueError("Canonical sign cache has the wrong number of rows")
        return signs
    rows = load_dataset(
        "OpenRLHF/preference_dataset_mixture2_and_safe_pku", split="train"
    )
    if len(rows) != expected_rows:
        raise ValueError(f"Dataset has {len(rows)} rows; expected {expected_rows}")
    signs = np.empty(expected_rows, dtype=np.int8)
    for index, row in enumerate(rows):
        signs[index] = (
            1 if canonical_hash(row["chosen"]) <= canonical_hash(row["rejected"]) else -1
        )
    np.save(path, signs)
    return signs


def fit_signed_pca(
    difference: np.ndarray,
    signs: np.ndarray,
    output: Path,
    components: int,
    seed: int,
) -> np.ndarray:
    if output.exists():
        return np.load(output)["components"].astype(np.float32)
    scratch_path = output.with_suffix(".scratch.npy")
    scratch = open_memmap(
        scratch_path, mode="w+", dtype=np.float32, shape=difference.shape
    )
    for begin in range(0, len(difference), 4096):
        end = min(begin + 4096, len(difference))
        scratch[begin:end] = difference[begin:end] * signs[begin:end, None]
    scratch.flush()
    pca = PCA(
        n_components=components, svd_solver="randomized", random_state=seed
    ).fit(scratch)
    np.savez_compressed(
        output,
        components=pca.components_.astype(np.float32),
        mean=pca.mean_.astype(np.float32),
        explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
    )
    del scratch
    scratch_path.unlink()
    return pca.components_.astype(np.float32)


def softmax(value: np.ndarray) -> np.ndarray:
    return np.exp(value - logsumexp(value))


def benchmark_data(root: Path, benchmark: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    directory = root / benchmark
    embeddings = np.load(directory / "embeddings.npy", mmap_mode="r")
    labels = np.load(directory / "labels.npz")
    if benchmark == "rpr":
        return (
            embeddings,
            labels["preferred"],
            labels["category"],
            list(labels["category_names"]),
        )
    category, names = category_ids_from_subsets(labels["subset"])
    return embeddings, np.zeros(len(embeddings), dtype=np.int8), category, names


def support_splits(
    category: np.ndarray, adaptation_size: int, seeds: int
) -> list[dict[int, np.ndarray]]:
    categories = np.unique(category)
    splits = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        splits.append(
            {
                int(item): rng.choice(
                    np.flatnonzero(category == item),
                    size=min(adaptation_size, int(np.sum(category == item))),
                    replace=False,
                )
                for item in categories
            }
        )
    return splits


def signed_scores(base_scores: np.ndarray) -> np.ndarray:
    return np.concatenate([base_scores, -base_scores], axis=2)


def tta_correctness(
    scores: np.ndarray,
    preferred: np.ndarray,
    category: np.ndarray,
    supports: list[dict[int, np.ndarray]],
) -> np.ndarray:
    correctness = np.full((len(supports), len(scores)), np.nan, dtype=np.float32)
    for seed, support in enumerate(supports):
        for item in np.unique(category):
            indices = np.flatnonzero(category == item)
            adapt = support[int(item)]
            scale_rows = scores[adapt].reshape(-1, scores.shape[2])
            mean = scale_rows.mean(0)
            std = scale_rows.std(0, ddof=1)
            std[std < 1e-6] = 1.0
            normalized_adapt = (scores[adapt] - mean) / std
            margin = normalized_adapt[
                np.arange(len(adapt)), preferred[adapt]
            ] - normalized_adapt[np.arange(len(adapt)), 1 - preferred[adapt]]
            weights = softmax(-np.logaddexp(0.0, -margin).sum(0))
            evaluation = indices[~np.isin(indices, adapt)]
            prediction = np.argmax(((scores[evaluation] - mean) / std) @ weights, axis=1)
            correctness[seed, evaluation] = prediction == preferred[evaluation]
    return correctness


def macro_accuracy(correctness: np.ndarray, category: np.ndarray) -> float:
    return float(
        np.mean(
            [
                np.nanmean(correctness[..., category == item])
                for item in np.unique(category)
            ]
        )
    )


def hierarchical_difference(
    drm: np.ndarray,
    control: np.ndarray,
    category: np.ndarray,
    repetitions: int,
    seed: int,
    resample_categories: bool,
) -> list[float]:
    if control.ndim == 2:
        control = control[None, ...]
    categories = np.unique(category)
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float32)
    support_count = drm.shape[0]
    for repetition in range(repetitions):
        support = rng.integers(0, support_count, support_count)
        rotation = rng.integers(0, control.shape[0], support_count)
        category_values = []
        for item in categories:
            indices = np.flatnonzero(category == item)
            sampled = rng.choice(indices, size=len(indices), replace=True)
            drm_value = np.nanmean(drm[support][:, sampled])
            control_rows = control[rotation, support]
            control_value = np.nanmean(control_rows[:, sampled])
            category_values.append(float(drm_value - control_value))
        if resample_categories:
            selected = rng.integers(0, len(category_values), len(category_values))
            draws[repetition] = np.mean(np.asarray(category_values)[selected])
        else:
            draws[repetition] = np.mean(category_values)
    return list(map(float, np.quantile(draws, [0.025, 0.975])))


def subspace_overlap(first: np.ndarray, second: np.ndarray) -> float:
    singular = np.linalg.svd(first @ second.T, compute_uv=False)
    return float(np.mean(singular))


def random_orthogonal(count: int, rng: np.random.Generator) -> np.ndarray:
    matrix = rng.standard_normal((count, count))
    orthogonal, _ = np.linalg.qr(matrix)
    return orthogonal.astype(np.float32)


def method_scores(
    embeddings: np.ndarray,
    drm_components: np.ndarray,
    canonical_components: np.ndarray,
    random_sign_components: np.ndarray,
    rotations: int,
    seed: int,
) -> dict[str, list[np.ndarray]]:
    embeddings_float = embeddings.astype(np.float32)
    drm_coordinates = np.einsum(
        "nrd,kd->nrk", embeddings_float, drm_components, optimize=True
    )
    canonical = np.einsum(
        "nrd,kd->nrk", embeddings_float, canonical_components, optimize=True
    )
    random_sign = np.einsum(
        "nrd,kd->nrk", embeddings_float, random_sign_components, optimize=True
    )
    rng = np.random.default_rng(seed)
    rotation_scores = []
    subspace_scores = []
    for _ in range(rotations):
        rotation = random_orthogonal(len(drm_components), rng)
        rotation_scores.append(signed_scores(drm_coordinates @ rotation.T))
        coefficients = rng.standard_normal(
            (len(drm_components), len(drm_components))
        ).astype(np.float32)
        coefficients /= np.linalg.norm(coefficients, axis=1, keepdims=True)
        subspace_scores.append(signed_scores(drm_coordinates @ coefficients.T))
    gaussian = rng.standard_normal(
        (len(drm_components), embeddings.shape[-1])
    ).astype(np.float32)
    gaussian /= np.linalg.norm(gaussian, axis=1, keepdims=True)
    gaussian_scores = np.einsum(
        "nrd,kd->nrk", embeddings_float, gaussian, optimize=True
    )
    existing_rng = np.random.default_rng(42)
    gaussian_100 = existing_rng.standard_normal(
        (2 * len(drm_components), embeddings.shape[-1])
    ).astype(np.float32)
    gaussian_100 /= np.linalg.norm(gaussian_100, axis=1, keepdims=True)
    return {
        "drm": [signed_scores(drm_coordinates)],
        "canonical_content_order_pca": [signed_scores(canonical)],
        "random_sign_pca": [signed_scores(random_sign)],
        "rotated_top_pc_basis": rotation_scores,
        "random_directions_in_top_pc_subspace": subspace_scores,
        "signed_full_space_gaussian": [signed_scores(gaussian_scores)],
        "existing_full_space_gaussian": [
            np.einsum(
                "nrd,kd->nrk", embeddings_float, gaussian_100, optimize=True
            )
        ],
    }


def evaluate_benchmark(
    root: Path,
    benchmark: str,
    drm_components: np.ndarray,
    canonical_components: np.ndarray,
    random_sign_components: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> dict:
    embeddings, preferred, category, names = benchmark_data(root, benchmark)
    adaptation_size = 5 if benchmark == "rpr" else 15
    supports = support_splits(category, adaptation_size, args.support_seeds)
    scores = method_scores(
        embeddings,
        drm_components,
        canonical_components,
        random_sign_components,
        args.rotations,
        seed,
    )
    correctness = {
        method: np.stack(
            [
                tta_correctness(values, preferred, category, supports)
                for values in method_scores_list
            ]
        )
        for method, method_scores_list in scores.items()
    }
    drm = correctness["drm"][0]
    summary = {}
    for position, (method, values) in enumerate(correctness.items()):
        point = float(np.mean([macro_accuracy(value, category) for value in values]))
        item = {
            "accuracy": point,
            "accuracy_by_variant": [
                macro_accuracy(value, category) for value in values
            ],
            "variants": int(len(values)),
        }
        if method != "drm":
            item["drm_minus_control"] = float(
                macro_accuracy(drm, category) - point
            )
            item["fixed_category_ci95"] = hierarchical_difference(
                drm,
                values,
                category,
                args.bootstrap,
                seed + 1000 + position,
                False,
            )
            item["category_resampled_ci95"] = hierarchical_difference(
                drm,
                values,
                category,
                args.bootstrap,
                seed + 2000 + position,
                True,
            )
        summary[method] = item
    return {
        "categories": names,
        "rows": int(len(embeddings)),
        "support_draws": args.support_seeds,
        "bootstrap_repetitions": args.bootstrap,
        "methods": summary,
    }


def evaluate_backbone(
    name: str,
    root: Path,
    signs: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict:
    difference = np.load(
        root / "results" / "drm_train_difference.npy", mmap_mode="r"
    )
    drm_archive = np.load(root / "results" / "drm_components.npz")
    drm_components = drm_archive["components"][: args.components].astype(np.float32)
    control_dir = args.output_dir / name
    control_dir.mkdir(parents=True, exist_ok=True)
    canonical = fit_signed_pca(
        difference,
        signs["canonical"],
        control_dir / "canonical_components.npz",
        args.components,
        args.pca_seed,
    )
    random_sign = fit_signed_pca(
        difference,
        signs["random"],
        control_dir / "random_sign_components_seed42.npz",
        args.components,
        args.pca_seed,
    )
    return {
        "hidden_size": int(difference.shape[1]),
        "train_rows": int(len(difference)),
        "subspace_overlap": {
            "canonical_vs_drm": subspace_overlap(canonical, drm_components),
            "random_sign_vs_drm": subspace_overlap(random_sign, drm_components),
        },
        **{
            benchmark: evaluate_benchmark(
                root,
                benchmark,
                drm_components,
                canonical,
                random_sign,
                args,
                args.pca_seed + 100 * BACKBONES.index(name),
            )
            for benchmark in BENCHMARKS
        },
    }


def render(result: dict, output: Path) -> None:
    methods = [
        "canonical_content_order_pca",
        "random_sign_pca",
        "rotated_top_pc_basis",
        "random_directions_in_top_pc_subspace",
        "signed_full_space_gaussian",
        "existing_full_space_gaussian",
    ]
    labels = [
        "Canonical order",
        "Random sign",
        "Rotated top-PC",
        "Random in top-PC",
        "Signed Gaussian",
        "Existing Gaussian",
    ]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for axis, benchmark in zip(axes, BENCHMARKS):
        x = np.arange(len(methods))
        for backbone_index, backbone in enumerate(BACKBONES):
            items = result[backbone][benchmark]["methods"]
            points = np.array([items[method]["drm_minus_control"] * 100 for method in methods])
            intervals = np.array(
                [items[method]["fixed_category_ci95"] for method in methods]
            ) * 100
            errors = np.vstack([points - intervals[:, 0], intervals[:, 1] - points])
            axis.errorbar(
                x + (backbone_index - 0.5) * 0.16,
                points,
                yerr=errors,
                fmt="o",
                capsize=3,
                color=COLORS[backbone_index * 2],
                label="Gemma-2B" if backbone == "gemma" else "Llama3-8B",
            )
        axis.axhline(0, color="#59636C", linestyle="--", linewidth=1)
        axis.set_xticks(x, labels, rotation=28, ha="right")
        axis.set_title("RewardBench" if benchmark == "rewardbench" else "RPR")
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("DRM minus control accuracy (points)")
    axes[0].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gemma_difference = np.load(
        args.gemma_root / "results" / "drm_train_difference.npy", mmap_mode="r"
    )
    signs_path = args.output_dir / "canonical_content_signs.npy"
    canonical = load_or_create_content_signs(signs_path, len(gemma_difference))
    rng = np.random.default_rng(args.pca_seed)
    random_sign = rng.choice([-1, 1], size=len(gemma_difference)).astype(np.int8)
    signs = {"canonical": canonical, "random": random_sign}
    result = {
        "protocol": {
            "support_draws": args.support_seeds,
            "rotations": args.rotations,
            "bootstrap": args.bootstrap,
            "primary_interval": "examples within fixed categories plus support draws",
            "secondary_interval": "examples, categories, and support draws",
        },
        "gemma": evaluate_backbone("gemma", args.gemma_root, signs, args),
        "llama": evaluate_backbone("llama", args.llama_root, signs, args),
    }
    (args.output_dir / "adaptation_subspace_controls.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    render(result, args.output_dir / "adaptation_subspace_controls.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
