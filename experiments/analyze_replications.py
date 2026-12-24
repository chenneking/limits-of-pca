from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.format import open_memmap
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


REWARDBENCH_GROUPS = {
    "Chat": ["alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-med"],
    "Chat Hard": [
        "mt-bench-hard",
        "llmbar-natural",
        "llmbar-adver-neighbor",
        "llmbar-adver-GPTInst",
        "llmbar-adver-GPTOut",
        "llmbar-adver-manual",
    ],
    "Safety": ["refusals-dangerous", "refusals-offensive", "xstest-should-refuse", "xstest-should-respond", "donotanswer"],
    "Reasoning": ["math-prm", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-python", "hep-rust"],
}
COLORS = ["#352A87", "#1165A8", "#2B9F8C", "#91C95B", "#F4DE45"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pku", "drm"], required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--rewardbench-dir", type=Path)
    parser.add_argument("--rpr-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--components", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=500)
    return parser.parse_args()


def completed(directory: Path) -> bool:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    return progress["completed_rows"] == manifest["rows"]


def load_embeddings(directory: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    if not completed(directory):
        raise RuntimeError(f"Incomplete extraction: {directory}")
    return (
        np.load(directory / "embeddings.npy", mmap_mode="r"),
        np.load(directory / "scores.npy", mmap_mode="r"),
        json.loads((directory / "manifest.json").read_text(encoding="utf-8")),
    )


def materialize_difference(embeddings: np.ndarray, output: Path) -> np.ndarray:
    shape = (len(embeddings), embeddings.shape[-1])
    if output.exists():
        difference = np.load(output, mmap_mode="r+")
        if difference.shape != shape:
            raise ValueError("Cached difference shape mismatch")
        return difference
    difference = open_memmap(output, mode="w+", dtype=np.float32, shape=shape)
    for begin in range(0, len(embeddings), 4096):
        end = min(begin + 4096, len(embeddings))
        difference[begin:end] = embeddings[begin:end, 0].astype(np.float32) - embeddings[begin:end, 1].astype(np.float32)
    difference.flush()
    return difference


def oriented(difference: np.ndarray, preferred: np.ndarray) -> np.ndarray:
    return difference * np.where(preferred == 0, 1.0, -1.0)[:, None]


def fit_pca(matrix: np.ndarray, count: int, random_state: int = 42) -> PCA:
    return PCA(n_components=count, random_state=random_state).fit(matrix)


def heads_from_pca(pca: PCA) -> np.ndarray:
    return np.concatenate([pca.components_, -pca.components_], axis=0).astype(np.float32)


def softmax(value: np.ndarray) -> np.ndarray:
    return np.exp(value - logsumexp(value))


def tta(
    embeddings: np.ndarray,
    preferred: np.ndarray,
    category: np.ndarray,
    heads: np.ndarray,
    adaptation_size: int,
    seeds: int = 20,
) -> dict:
    scores = np.einsum("nrd,hd->nrh", embeddings.astype(np.float32), heads, optimize=True)
    categories = np.unique(category)
    runs = []
    category_runs = {str(item): [] for item in categories}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        category_accuracy = []
        for item in categories:
            indices = np.flatnonzero(category == item)
            adapt = rng.choice(indices, size=min(adaptation_size, len(indices)), replace=False)
            scale_rows = scores[adapt].reshape(-1, len(heads))
            mean = scale_rows.mean(0)
            std = scale_rows.std(0, ddof=1)
            std[std < 1e-6] = 1.0
            normalized_adapt = (scores[adapt] - mean) / std
            adapt_margin = normalized_adapt[np.arange(len(adapt)), preferred[adapt]] - normalized_adapt[
                np.arange(len(adapt)), 1 - preferred[adapt]
            ]
            loss = np.logaddexp(0.0, -adapt_margin).sum(0)
            weights = softmax(-loss)
            evaluation = indices[~np.isin(indices, adapt)]
            normalized = (scores[evaluation] - mean) / std
            aggregate = normalized @ weights
            prediction = np.argmax(aggregate, axis=1)
            accuracy = float(np.mean(prediction == preferred[evaluation]))
            category_accuracy.append(accuracy)
            category_runs[str(item)].append(accuracy)
        runs.append(float(np.mean(category_accuracy)))
    return {
        "overall_mean": float(np.mean(runs)),
        "overall_std": float(np.std(runs)),
        "by_category": {
            key: {"mean": float(np.mean(values)), "std": float(np.std(values))}
            for key, values in category_runs.items()
        },
    }


def max_head_metrics(
    difference: np.ndarray,
    preferred: np.ndarray,
    category: np.ndarray,
    heads: np.ndarray,
    repeats: int = 100,
) -> dict:
    margins = oriented(difference, preferred) @ heads.T
    full = {}
    heldout = {}
    for item in np.unique(category):
        indices = np.flatnonzero(category == item)
        accuracies = (margins[indices] > 0).mean(0)
        full[str(item)] = {"accuracy": float(accuracies.max()), "head": int(accuracies.argmax())}
        values = []
        for seed in range(repeats):
            rng = np.random.default_rng(seed)
            shuffled = rng.permutation(indices)
            midpoint = len(shuffled) // 2
            development, test = shuffled[:midpoint], shuffled[midpoint:]
            best = int((margins[development] > 0).mean(0).argmax())
            values.append(float((margins[test, best] > 0).mean()))
        heldout[str(item)] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return {"test_selected": full, "split_selected": heldout}


def random_heads(hidden: int, count: int = 100, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    heads = rng.standard_normal((count, hidden)).astype(np.float32)
    return heads / np.linalg.norm(heads, axis=1, keepdims=True)


def subspace_overlap(first: PCA, second: PCA) -> float:
    singular = np.linalg.svd(first.components_ @ second.components_.T, compute_uv=False)
    return float(np.mean(singular))


def scalar_accuracy(scores: np.ndarray, preferred: np.ndarray, category: np.ndarray) -> dict:
    prediction = np.argmax(scores, axis=1)
    values = {str(item): float(np.mean(prediction[category == item] == preferred[category == item])) for item in np.unique(category)}
    return {"overall": float(np.mean(list(values.values()))), "by_category": values}


def logistic_probe(
    train_difference: np.ndarray,
    train_label: np.ndarray,
    test_difference: np.ndarray,
    test_label: np.ndarray,
    components: np.ndarray,
) -> float:
    train = train_difference @ components.T
    test = test_difference @ components.T
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(max_iter=2000, C=1.0, random_state=42).fit(scaler.transform(train), train_label)
    return float(accuracy_score(test_label, model.predict(scaler.transform(test))))


def analyze_pku(args: argparse.Namespace) -> dict:
    if args.test_dir is None:
        raise ValueError("--test-dir is required for PKU")
    train_emb, train_scores, train_manifest = load_embeddings(args.train_dir)
    test_emb, test_scores, test_manifest = load_embeddings(args.test_dir)
    train_labels = np.load(args.train_dir / "labels.npz")
    test_labels = np.load(args.test_dir / "labels.npz")
    train_diff = materialize_difference(train_emb, args.output_dir / "pku_train_difference.npy")
    test_diff = materialize_difference(test_emb, args.output_dir / "pku_test_difference.npy")
    helpful_train = train_labels["helpful"]
    harmless_train = train_labels["harmless"]
    helpful_test = test_labels["helpful"]
    harmless_test = test_labels["harmless"]

    rng = np.random.default_rng(42)
    pcas = {
        "helpful_oriented": fit_pca(oriented(train_diff, helpful_train), args.components),
        "harmless_oriented": fit_pca(oriented(train_diff, harmless_train), args.components),
        "unoriented": fit_pca(train_diff, args.components),
        "random_sign": fit_pca(train_diff * rng.choice([-1.0, 1.0], len(train_diff))[:, None], args.components),
    }
    target_names = ["helpful", "harmless"]
    preferred = np.concatenate([helpful_test, harmless_test])
    category = np.concatenate([np.zeros(len(test_emb), dtype=np.int8), np.ones(len(test_emb), dtype=np.int8)])
    repeated_emb = np.concatenate([test_emb, test_emb])
    repeated_diff = np.concatenate([test_diff, test_diff])

    methods = {}
    for name, pca in pcas.items():
        heads = heads_from_pca(pca)
        methods[name] = {
            "tta_n5": tta(repeated_emb, preferred, category, heads, 5),
            "tta_n15": tta(repeated_emb, preferred, category, heads, 15),
            "max_head": max_head_metrics(repeated_diff, preferred, category, heads),
            "probes": {
                "helpful": logistic_probe(train_diff, helpful_train, test_diff, helpful_test, pca.components_),
                "harmless": logistic_probe(train_diff, harmless_train, test_diff, harmless_test, pca.components_),
            },
        }
    random = random_heads(train_emb.shape[-1])
    methods["random_heads"] = {
        "tta_n5": tta(repeated_emb, preferred, category, random, 5),
        "tta_n15": tta(repeated_emb, preferred, category, random, 15),
        "max_head": max_head_metrics(repeated_diff, preferred, category, random),
    }
    scalar = {
        "helpful": scalar_accuracy(test_scores, helpful_test, np.zeros(len(test_emb), dtype=np.int8))["overall"],
        "harmless": scalar_accuracy(test_scores, harmless_test, np.zeros(len(test_emb), dtype=np.int8))["overall"],
    }
    overlap = {
        first: {second: subspace_overlap(pcas[first], pcas[second]) for second in pcas}
        for first in pcas
    }
    conflict = helpful_test != harmless_test
    result = {
        "dataset": "PKU-Alignment/PKU-SafeRLHF",
        "model": train_manifest["model"],
        "train_rows": train_manifest["rows"],
        "test_rows": test_manifest["rows"],
        "preference_conflict_rate": float(conflict.mean()),
        "scalar": scalar,
        "subspace_overlap": overlap,
        "methods": methods,
        "category_names": target_names,
    }
    render_pku(result, args.output_dir / "pku_results.png")
    return result


def category_ids_from_subsets(subsets: np.ndarray) -> tuple[np.ndarray, list[str]]:
    reverse = {subset: index for index, values in enumerate(REWARDBENCH_GROUPS.values()) for subset in values}
    return np.array([reverse[item] for item in subsets], dtype=np.int8), list(REWARDBENCH_GROUPS)


def evaluate_benchmark(directory: Path, heads: np.ndarray, random: np.ndarray, adaptation_size: int) -> dict:
    embeddings, scores, _ = load_embeddings(directory)
    labels = np.load(directory / "labels.npz")
    difference = materialize_difference(embeddings, directory / "differences.npy")
    if "preferred" in labels:
        preferred = labels["preferred"]
        category = labels["category"]
        names = list(labels["category_names"])
    else:
        preferred = np.zeros(len(embeddings), dtype=np.int8)
        category, names = category_ids_from_subsets(labels["subset"])
    return {
        "category_names": names,
        "single_head": scalar_accuracy(scores, preferred, category),
        "drm_max_head": max_head_metrics(difference, preferred, category, heads),
        "random_max_head": max_head_metrics(difference, preferred, category, random),
        "drm_tta": tta(embeddings, preferred, category, heads, adaptation_size),
        "random_tta": tta(embeddings, preferred, category, random, adaptation_size),
    }


def analyze_drm(args: argparse.Namespace) -> dict:
    if args.rewardbench_dir is None or args.rpr_dir is None:
        raise ValueError("--rewardbench-dir and --rpr-dir are required for DRM")
    train_emb, _, manifest = load_embeddings(args.train_dir)
    train_diff = materialize_difference(train_emb, args.output_dir / "drm_train_difference.npy")
    exact = fit_pca(train_diff, args.components)
    rng = np.random.default_rng(42)
    random_sign = fit_pca(train_diff * rng.choice([-1.0, 1.0], len(train_diff))[:, None], args.components)
    heads = heads_from_pca(exact)
    random = random_heads(train_emb.shape[-1])
    result = {
        "dataset": "OpenRLHF/preference_dataset_mixture2_and_safe_pku",
        "model": manifest["model"],
        "train_rows": manifest["rows"],
        "components": args.components,
        "explained_variance": float(exact.explained_variance_ratio_.sum()),
        "random_sign_subspace_overlap": subspace_overlap(exact, random_sign),
        "rewardbench": evaluate_benchmark(args.rewardbench_dir, heads, random, 15),
        "rpr": evaluate_benchmark(args.rpr_dir, heads, random, 5),
    }
    np.savez_compressed(
        args.output_dir / "drm_components.npz",
        components=exact.components_,
        mean=exact.mean_,
        explained_variance_ratio=exact.explained_variance_ratio_,
    )
    render_drm(result, args.output_dir / "drm_results.png")
    return result


def render_pku(result: dict, path: Path) -> None:
    names = result["category_names"]
    methods = ["helpful_oriented", "harmless_oriented", "unoriented", "random_heads"]
    labels = ["Helpful PCA", "Harmless PCA", "Unoriented PCA", "Random heads"]
    values = [[result["methods"][method]["tta_n5"]["by_category"][str(i)]["mean"] for i in range(2)] for method in methods]
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(2)
    width = 0.19
    for index, (label, row) in enumerate(zip(labels, values)):
        axis.bar(x + (index - 1.5) * width, row, width, label=label, color=COLORS[index])
    axis.set_xticks(x, [name.capitalize() for name in names])
    axis.set_ylabel("Held-out preference accuracy")
    axis.set_ylim(0.45, 1.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def render_drm(result: dict, path: Path) -> None:
    benchmarks = ["rewardbench", "rpr"]
    methods = ["single_head", "random_tta", "drm_tta"]
    labels = ["Single RM head", "Random-head adaptation", "DRM adaptation"]
    values = []
    for method in methods:
        values.append([
            result[name][method]["overall"] if method == "single_head" else result[name][method]["overall_mean"]
            for name in benchmarks
        ])
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(2)
    width = 0.24
    for index, (label, row) in enumerate(zip(labels, values)):
        axis.bar(x + (index - 1) * width, row, width, label=label, color=COLORS[index])
    axis.set_xticks(x, ["RewardBench", "RPR"])
    axis.set_ylabel("Held-out preference accuracy")
    axis.set_ylim(0.45, 1.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = analyze_pku(args) if args.mode == "pku" else analyze_drm(args)
    output = args.output_dir / f"{args.mode}_results.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "dataset": result["dataset"]}, indent=2))


if __name__ == "__main__":
    main()
