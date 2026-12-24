from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BUDGETS = [5, 10, 25, 50, 100, 250, 1000]
TARGETS = ["helpful", "harmless"]
COLORS = ["#352A87", "#2B9F8C", "#F4DE45"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replication-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20)
    return parser.parse_args()


def stratified_indices(label: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    counts = [budget // 2, budget - budget // 2]
    selected = [rng.choice(np.flatnonzero(label == value), size=counts[value], replace=False) for value in [0, 1]]
    return rng.permutation(np.concatenate(selected))


def fit_predict(train: np.ndarray, test: np.ndarray, label: np.ndarray, indices: np.ndarray):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=3000, solver="liblinear", random_state=42),
    ).fit(train[indices], label[indices])
    prediction = model.predict(test)
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    direction = classifier.coef_[0] / scaler.scale_
    direction /= np.linalg.norm(direction)
    score = model.decision_function(test)
    return prediction, direction, score


def direction_stability(directions: list[np.ndarray]) -> float:
    values = [float(first @ second) for first, second in combinations(directions, 2)]
    return float(np.mean(values))


def score_stability(scores: list[np.ndarray]) -> float:
    values = [
        float(np.corrcoef(first, second)[0, 1]) for first, second in combinations(scores, 2)
    ]
    return float(np.mean(values))


def prediction_stability(predictions: list[np.ndarray]) -> float:
    values = [
        float(np.mean(first == second)) for first, second in combinations(predictions, 2)
    ]
    return float(np.mean(values))


def covariance_weighted_stability(
    test: np.ndarray, directions: list[np.ndarray]
) -> float:
    centered = test - np.mean(test, axis=0, keepdims=True)
    projected = centered @ np.stack(directions).T
    correlation = np.corrcoef(projected, rowvar=False)
    upper = correlation[np.triu_indices_from(correlation, k=1)]
    return float(np.mean(upper))


def render(summary: dict, baselines: dict, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.5))
    for index, method in enumerate(["raw", "pca50", "random50"]):
        rows = summary[method]
        budgets = [row["budget"] for row in rows]
        axes[0].plot(
            budgets,
            [row["macro_accuracy_mean"] for row in rows],
            marker="o",
            color=COLORS[index],
            label=method,
        )
        axes[1].plot(
            budgets,
            [row["joint_conflict_accuracy_mean"] for row in rows],
            marker="o",
            color=COLORS[index],
            label=method,
        )
    axes[0].axhline(baselines["scalar_macro"], color="0.5", linestyle="--", label="scalar RM")
    axes[0].axhline(baselines["drm_tta_macro"], color="0.7", linestyle=":", label="DRM adaptation")
    axes[1].axhline(0.25, color="0.5", linestyle="--", label="chance joint accuracy")
    for axis, title in zip(axes, ["All PKU test pairs", "Helpfulness–safety conflicts"]):
        axis.set_xscale("log")
        axis.set_xticks(BUDGETS, [str(value) for value in BUDGETS])
        axis.set_xlabel("Factor labels per dimension")
        axis.set_ylabel("Preference accuracy")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0.45, 1.0)
    axes[1].set_ylim(0.15, 0.36)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dir = args.replication_root / "pku-train"
    test_dir = args.replication_root / "pku-test"
    train_difference = np.load(args.replication_root / "results" / "pku_train_difference.npy", mmap_mode="r")
    test_difference = np.load(args.replication_root / "results" / "pku_test_difference.npy", mmap_mode="r")
    train_labels = np.load(train_dir / "labels.npz")
    test_labels = np.load(test_dir / "labels.npz")
    labels_train = {target: train_labels[target] for target in TARGETS}
    labels_test = {target: test_labels[target] for target in TARGETS}
    conflict = labels_test["helpful"] != labels_test["harmless"]

    pca = PCA(n_components=50, svd_solver="covariance_eigh").fit(train_difference)
    rng = np.random.default_rng(42)
    projection = rng.standard_normal((train_difference.shape[1], 50)).astype(np.float32)
    projection /= np.linalg.norm(projection, axis=0, keepdims=True)
    feature_sets = {
        "raw": (train_difference, test_difference),
        "pca50": (train_difference @ pca.components_.T, test_difference @ pca.components_.T),
        "random50": (train_difference @ projection, test_difference @ projection),
    }

    raw_rows = []
    summary = {method: [] for method in feature_sets}
    for method, (train, test) in feature_sets.items():
        for budget in BUDGETS:
            seed_rows = []
            directions = {target: [] for target in TARGETS}
            scores = {target: [] for target in TARGETS}
            prediction_runs = {target: [] for target in TARGETS}
            for seed in range(args.seeds):
                predictions = {}
                for target_index, target in enumerate(TARGETS):
                    sample_rng = np.random.default_rng(seed * 17 + target_index)
                    indices = stratified_indices(labels_train[target], budget, sample_rng)
                    predictions[target], direction, score = fit_predict(
                        train, test, labels_train[target], indices
                    )
                    directions[target].append(direction)
                    scores[target].append(score)
                    prediction_runs[target].append(predictions[target])
                accuracies = {
                    target: float(np.mean(predictions[target] == labels_test[target])) for target in TARGETS
                }
                joint_conflict = float(
                    np.mean(
                        (predictions["helpful"][conflict] == labels_test["helpful"][conflict])
                        & (predictions["harmless"][conflict] == labels_test["harmless"][conflict])
                    )
                )
                row = {
                    "method": method,
                    "budget": budget,
                    "seed": seed,
                    **{f"{target}_accuracy": value for target, value in accuracies.items()},
                    "macro_accuracy": float(np.mean(list(accuracies.values()))),
                    "joint_conflict_accuracy": joint_conflict,
                }
                raw_rows.append(row)
                seed_rows.append(row)
            summary[method].append(
                {
                    "budget": budget,
                    "macro_accuracy_mean": float(np.mean([row["macro_accuracy"] for row in seed_rows])),
                    "macro_accuracy_std": float(np.std([row["macro_accuracy"] for row in seed_rows])),
                    "joint_conflict_accuracy_mean": float(
                        np.mean([row["joint_conflict_accuracy"] for row in seed_rows])
                    ),
                    "joint_conflict_accuracy_std": float(
                        np.std([row["joint_conflict_accuracy"] for row in seed_rows])
                    ),
                    "helpful_direction_stability": direction_stability(directions["helpful"]),
                    "harmless_direction_stability": direction_stability(directions["harmless"]),
                    "helpful_covariance_weighted_stability": covariance_weighted_stability(
                        test, directions["helpful"]
                    ),
                    "harmless_covariance_weighted_stability": covariance_weighted_stability(
                        test, directions["harmless"]
                    ),
                    "helpful_score_correlation": score_stability(scores["helpful"]),
                    "harmless_score_correlation": score_stability(scores["harmless"]),
                    "helpful_prediction_agreement": prediction_stability(
                        prediction_runs["helpful"]
                    ),
                    "harmless_prediction_agreement": prediction_stability(
                        prediction_runs["harmless"]
                    ),
                }
            )

    existing = json.loads((args.replication_root / "results" / "pku_results.json").read_text())
    baselines = {
        "scalar_macro": float(np.mean(list(existing["scalar"].values()))),
        "drm_tta_macro": existing["methods"]["helpful_oriented"]["tta_n15"]["overall_mean"],
        "random_tta_macro": existing["methods"]["random_heads"]["tta_n15"]["overall_mean"],
        "conflict_rate": float(conflict.mean()),
    }
    result = {"baselines": baselines, "summary": summary, "rows": raw_rows}
    (args.output_dir / "low_supervision_pku.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "low_supervision_bases.npz",
        pca_components=pca.components_,
        random_projection=projection,
    )
    render(summary, baselines, args.output_dir / "low_supervision_pku.png")
    print(json.dumps({"baselines": baselines, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
