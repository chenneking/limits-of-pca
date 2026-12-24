from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge


VARIANCE_PROFILES = {
    "equal": np.ones(5),
    "mild": np.array([1.8, 1.4, 1.15, 1.0, 0.9]),
    "separated": np.array([4.0, 2.5, 1.5, 0.8, 0.4]),
}
COLORS = ["#352A87", "#2B9F8C", "#F4DE45"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--supervision", type=int, default=25)
    parser.add_argument("--noise", type=float, default=0.25)
    return parser.parse_args()


def orthonormal_mixing(rng: np.random.Generator, dimension: int, factors: int) -> np.ndarray:
    matrix = rng.standard_normal((dimension, factors))
    return np.linalg.qr(matrix)[0][:, :factors]


def axis_recovery(estimated: np.ndarray, truth: np.ndarray) -> float:
    estimated = estimated / np.linalg.norm(estimated, axis=1, keepdims=True)
    truth = truth / np.linalg.norm(truth, axis=1, keepdims=True)
    similarity = np.abs(estimated @ truth.T)
    rows, columns = linear_sum_assignment(-similarity)
    return float(similarity[rows, columns].mean())


def subspace_overlap(first: np.ndarray, second: np.ndarray) -> float:
    first_q = np.linalg.qr(first.T)[0]
    second_q = np.linalg.qr(second.T)[0]
    return float(np.linalg.svd(first_q.T @ second_q, compute_uv=False).mean())


def simulate(args: argparse.Namespace, profile: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    factor_count = len(VARIANCE_PROFILES[profile])
    mixing = orthonormal_mixing(rng, args.dimension, factor_count)
    latent = rng.standard_normal((args.samples, factor_count)) * np.sqrt(VARIANCE_PROFILES[profile])
    response_difference = latent @ mixing.T + args.noise * rng.standard_normal((args.samples, args.dimension))
    preference_weight = rng.standard_normal(factor_count)
    preference = np.where(latent @ preference_weight >= 0, 1.0, -1.0)
    preferred_difference = response_difference * preference[:, None]
    random_sign = response_difference * rng.choice([-1.0, 1.0], args.samples)[:, None]

    preferred_pca = PCA(n_components=factor_count, random_state=seed).fit(preferred_difference)
    random_pca = PCA(n_components=factor_count, random_state=seed).fit(random_sign)

    labeled = rng.choice(args.samples, size=args.supervision, replace=False)
    supervised = Ridge(alpha=1.0).fit(response_difference[labeled], latent[labeled]).coef_

    intervention_directions = []
    for factor in range(factor_count):
        changes = mixing[:, factor] + args.noise * rng.standard_normal((args.supervision, args.dimension))
        intervention_directions.append(changes.mean(0))
    intervention_directions = np.array(intervention_directions)

    second_moment = response_difference.T @ response_difference / args.samples
    signed_second_moment = random_sign.T @ random_sign / args.samples
    covariance = np.cov(response_difference, rowvar=False, bias=True)
    signed_covariance = np.cov(random_sign, rowvar=False, bias=True)
    mean = response_difference.mean(0)
    signed_mean = random_sign.mean(0)
    predicted_covariance_difference = np.outer(mean, mean) - np.outer(signed_mean, signed_mean)

    return {
        "profile": profile,
        "seed": seed,
        "pca_axis_recovery": axis_recovery(preferred_pca.components_, mixing.T),
        "supervised_axis_recovery": axis_recovery(supervised, mixing.T),
        "intervention_axis_recovery": axis_recovery(intervention_directions, mixing.T),
        "preferred_random_subspace_overlap": subspace_overlap(
            preferred_pca.components_, random_pca.components_
        ),
        "second_moment_sign_error": float(np.max(np.abs(second_moment - signed_second_moment))),
        "centering_identity_error": float(
            np.max(np.abs((signed_covariance - covariance) - predicted_covariance_difference))
        ),
    }


def summarize(rows: list[dict]) -> dict:
    result = {}
    metrics = [
        "pca_axis_recovery",
        "supervised_axis_recovery",
        "intervention_axis_recovery",
        "preferred_random_subspace_overlap",
        "second_moment_sign_error",
        "centering_identity_error",
    ]
    for profile in VARIANCE_PROFILES:
        selected = [row for row in rows if row["profile"] == profile]
        result[profile] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in selected])),
                "std": float(np.std([row[metric] for row in selected])),
            }
            for metric in metrics
        }
    return result


def render(summary: dict, output: Path) -> None:
    profiles = list(VARIANCE_PROFILES)
    methods = ["pca_axis_recovery", "supervised_axis_recovery", "intervention_axis_recovery"]
    labels = ["PCA", "25 factor labels", "25 interventions"]
    x = np.arange(len(profiles))
    width = 0.24
    figure, axis = plt.subplots(figsize=(8.4, 4.6))
    for index, (method, label) in enumerate(zip(methods, labels)):
        means = [summary[profile][method]["mean"] for profile in profiles]
        errors = [summary[profile][method]["std"] for profile in profiles]
        axis.bar(x + (index - 1) * width, means, width, yerr=errors, label=label, color=COLORS[index])
    axis.set_xticks(x, ["Equal variance", "Mildly separated", "Clearly separated"])
    axis.set_ylim(0.4, 1.03)
    axis.set_ylabel("Matched ground-truth axis cosine")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=3)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def write_report(summary: dict, output: Path) -> None:
    equal = summary["equal"]
    separated = summary["separated"]
    lines = [
        "# Synthetic Preference-Factor Identifiability",
        "",
        "Row-wise sign changes preserve the uncentered second moment exactly. Centered covariance changes only through the difference between two mean outer products.",
        "",
        f"- Maximum numerical second-moment error: {max(summary[p]['second_moment_sign_error']['mean'] for p in summary):.2e}",
        f"- Maximum numerical centering-identity error: {max(summary[p]['centering_identity_error']['mean'] for p in summary):.2e}",
        f"- Equal-variance PCA axis recovery: {equal['pca_axis_recovery']['mean']:.3f}",
        f"- Equal-variance supervised recovery: {equal['supervised_axis_recovery']['mean']:.3f}",
        f"- Equal-variance intervention recovery: {equal['intervention_axis_recovery']['mean']:.3f}",
        f"- Separated-variance PCA axis recovery: {separated['pca_axis_recovery']['mean']:.3f}",
        "",
        "The equal-variance latent distribution is invariant to arbitrary orthogonal rotations. It therefore admits multiple semantic factor systems with the same observed covariance. Unequal factor variances supply an identifying assumption; sparse labels or interventions supply direct semantic anchors.",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [simulate(args, profile, seed) for profile in VARIANCE_PROFILES for seed in range(args.seeds)]
    summary = summarize(rows)
    result = {"config": vars(args) | {"output_dir": str(args.output_dir)}, "summary": summary, "rows": rows}
    (args.output_dir / "synthetic_identifiability.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    write_report(summary, args.output_dir / "synthetic_identifiability.md")
    render(summary, args.output_dir / "synthetic_identifiability.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
