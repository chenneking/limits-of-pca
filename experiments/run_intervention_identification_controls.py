from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

try:
    from experiments.helpsteer import FACTOR_NAMES, build_frame, load_labels
except ModuleNotFoundError:
    from helpsteer import FACTOR_NAMES, build_frame, load_labels


TARGET_FACTORS = [
    "factual_correctness",
    "instruction_following",
    "completeness",
    "concision",
    "formatting",
]
LAMBDAS = [0.01, 0.1, 1.0, 10.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rewrites", type=Path, required=True)
    parser.add_argument("--gemma-preference", type=Path, required=True)
    parser.add_argument("--offset-preference", type=Path, required=True)
    parser.add_argument("--gemma-counterfactual", type=Path, required=True)
    parser.add_argument("--offset-counterfactual", type=Path, required=True)
    parser.add_argument("--gemma-components", type=Path)
    parser.add_argument("--offset-components", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--components", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=8)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fit_predictions(
    preference_path: Path,
    counterfactual_path: Path,
    train: np.ndarray,
    pca_train: np.ndarray,
    calibration: np.ndarray,
    preference_sign: np.ndarray,
    targets: np.ndarray,
    components: int,
    seed: int,
    jobs: int,
    components_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    preference_archive = np.load(preference_path)
    counterfactual_archive = np.load(counterfactual_path)
    preference = preference_archive["embeddings"].astype(np.float32)
    counterfactual = counterfactual_archive["embeddings"].astype(np.float32)
    preference_delta = preference[:, 1] - preference[:, 0]
    counterfactual_delta = counterfactual[:, 1] - counterfactual[:, 0]
    if components_path is None:
        chosen = preference_delta[pca_train] * preference_sign[pca_train, None]
        pca = PCA(n_components=components, svd_solver="randomized", random_state=seed).fit(chosen)
        basis = pca.components_
        explained_variance = float(pca.explained_variance_ratio_.sum())
        basis_source = "helpsteer_preference_pca"
    else:
        archive = np.load(components_path)
        basis = archive["components"][:components].astype(np.float32)
        explained_variance = float(archive["explained_variance_ratio"][:components].sum())
        basis_source = str(components_path)
    preference_pc = preference_delta @ basis.T
    counterfactual_pc = counterfactual_delta @ basis.T
    scaler = StandardScaler().fit(preference_pc[train])
    train_pc = scaler.transform(preference_pc[train])
    calibration_pc = scaler.transform(preference_pc[calibration])
    counterfactual_pc = scaler.transform(counterfactual_pc)
    zero_pc = scaler.transform(np.zeros((1, components), dtype=np.float32))
    target_indices = [FACTOR_NAMES.index(factor) for factor in TARGET_FACTORS]
    train_targets = targets[train][:, target_indices]
    effects = np.empty((len(counterfactual_pc), len(TARGET_FACTORS)), dtype=np.float32)
    calibration_predictions = np.empty(
        (int(calibration.sum()), len(TARGET_FACTORS)), dtype=np.float32
    )
    probe_details = {}
    for factor_index, factor in enumerate(TARGET_FACTORS):
        model = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9],
            alphas=np.logspace(-3, 0.5, 24),
            cv=5,
            max_iter=10_000,
            n_jobs=jobs,
            random_state=seed,
        ).fit(train_pc, train_targets[:, factor_index])
        effects[:, factor_index] = model.predict(counterfactual_pc) - model.predict(zero_pc)[0]
        calibration_predictions[:, factor_index] = model.predict(calibration_pc)
        probe_details[factor] = {"alpha": float(model.alpha_), "l1_ratio": float(model.l1_ratio_)}
    calibration_scale = np.std(calibration_predictions, axis=0, ddof=1)
    calibration_scale = np.maximum(calibration_scale, 1e-6)
    return effects / calibration_scale, calibration_scale, {
        "model": str(preference_archive["model"]),
        "calibration_spearman": {
            factor: float(spearmanr(targets[calibration, target_indices[index]], calibration_predictions[:, index]).statistic)
            for index, factor in enumerate(TARGET_FACTORS)
        },
        "explained_variance": explained_variance,
        "basis_source": basis_source,
        "probes": probe_details,
    }


def grouped_bootstrap(
    values: np.ndarray,
    prompts: np.ndarray,
    statistic,
    repetitions: int,
    seed: int,
) -> list[float]:
    unique, inverse = np.unique(prompts, return_inverse=True)
    groups = [np.flatnonzero(inverse == index) for index in range(len(unique))]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repetitions):
        selected = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[index] for index in selected])
        samples.append(statistic(values[rows]))
    return [float(np.nanquantile(samples, 0.025)), float(np.nanquantile(samples, 0.975))]


def selectivity_values(oriented: np.ndarray, factor_index: int) -> dict[str, float]:
    other = [index for index in range(oriented.shape[1]) if index != factor_index]
    target = float(np.median(np.abs(oriented[:, factor_index])))
    off = np.abs(oriented[:, other])
    denominators = {
        "median_off_target": float(np.median(off)),
        "mean_off_target": float(np.mean(off)),
        "median_max_off_target": float(np.median(np.max(off, axis=1))),
        "median_l2_off_target": float(np.median(np.linalg.norm(off, axis=1) / np.sqrt(len(other)))),
    }
    return {
        "median_target": target,
        **denominators,
        **{
            name.replace("off_target", "selectivity"): target / max(value, 1e-12)
            for name, value in denominators.items()
        },
    }


def evaluate(
    gemma: np.ndarray,
    offset: np.ndarray,
    mask: np.ndarray,
    row_factors: np.ndarray,
    expected: np.ndarray,
    prompts: np.ndarray,
    bootstrap: int,
    seed: int,
) -> dict:
    factors = {}
    passing = []
    margins = []
    for factor_index, factor in enumerate(TARGET_FACTORS):
        rows = mask & (row_factors == factor)
        factor_expected = expected[rows]
        gemma_oriented = gemma[rows] * factor_expected[:, None]
        offset_oriented = offset[rows] * factor_expected[:, None]
        gemma_correct = gemma_oriented[:, factor_index] > 0
        offset_correct = offset_oriented[:, factor_index] > 0
        gemma_accuracy = float(gemma_correct.mean())
        offset_accuracy = float(offset_correct.mean())
        gemma_accuracy_ci = grouped_bootstrap(
            gemma_correct[:, None].astype(float),
            prompts[rows],
            lambda values: float(values.mean()),
            bootstrap,
            seed + factor_index,
        )
        offset_accuracy_ci = grouped_bootstrap(
            offset_correct[:, None].astype(float),
            prompts[rows],
            lambda values: float(values.mean()),
            bootstrap,
            seed + 100 + factor_index,
        )
        gemma_selectivity = selectivity_values(gemma_oriented, factor_index)
        offset_selectivity = selectivity_values(offset_oriented, factor_index)
        ratio_names = [
            "median_selectivity",
            "mean_selectivity",
            "median_max_selectivity",
            "median_l2_selectivity",
        ]
        gemma_ci = {
            name: grouped_bootstrap(
                gemma_oriented,
                prompts[rows],
                lambda values, name=name: selectivity_values(values, factor_index)[name],
                bootstrap,
                seed + 200 + factor_index * 10 + position,
            )
            for position, name in enumerate(ratio_names)
        }
        offset_ci = {
            name: grouped_bootstrap(
                offset_oriented,
                prompts[rows],
                lambda values, name=name: selectivity_values(values, factor_index)[name],
                bootstrap,
                seed + 400 + factor_index * 10 + position,
            )
            for position, name in enumerate(ratio_names)
        }
        agreement = float(
            np.mean(np.sign(gemma[rows, factor_index]) == np.sign(offset[rows, factor_index]))
        )
        passes = (
            gemma_accuracy >= 0.70
            and offset_accuracy >= 0.70
            and gemma_accuracy_ci[0] > 0.60
            and offset_accuracy_ci[0] > 0.60
            and gemma_selectivity["mean_selectivity"] >= 2.0
            and offset_selectivity["mean_selectivity"] >= 2.0
            and agreement >= 0.70
        )
        if passes:
            passing.append(factor)
        margins.extend(
            [
                min(gemma_accuracy / 0.70, 1.0),
                min(offset_accuracy / 0.70, 1.0),
                min(gemma_selectivity["mean_selectivity"] / 2.0, 1.0),
                min(offset_selectivity["mean_selectivity"] / 2.0, 1.0),
                min(agreement / 0.70, 1.0),
            ]
        )
        factors[factor] = {
            "rows": int(rows.sum()),
            "gemma_accuracy": gemma_accuracy,
            "gemma_accuracy_ci": gemma_accuracy_ci,
            "offset_accuracy": offset_accuracy,
            "offset_accuracy_ci": offset_accuracy_ci,
            "gemma_selectivity": gemma_selectivity,
            "gemma_selectivity_ci": gemma_ci,
            "offset_selectivity": offset_selectivity,
            "offset_selectivity_ci": offset_ci,
            "cross_backbone_agreement": agreement,
            "passes_original_gate": passes,
        }
    return {
        "rows": int(mask.sum()),
        "passing_factors": passing,
        "pass_count": len(passing),
        "clipped_gate_margin": float(np.mean(margins)),
        "factors": factors,
    }


def spillover(
    predictions: np.ndarray,
    mask: np.ndarray,
    row_factors: np.ndarray,
    expected: np.ndarray,
) -> dict:
    raw = np.empty((len(TARGET_FACTORS), len(TARGET_FACTORS)))
    for factor_index, factor in enumerate(TARGET_FACTORS):
        rows = mask & (row_factors == factor)
        raw[factor_index] = np.mean(predictions[rows] * expected[rows, None], axis=0)
    diagonal = np.diag(raw)
    normalized = raw / np.where(np.abs(diagonal) < 1e-12, 1.0, diagonal)[:, None]
    return {"standardized": raw.tolist(), "target_normalized": normalized.tolist()}


def causal_rotation(
    predictions: np.ndarray,
    development: np.ndarray,
    row_factors: np.ndarray,
    expected: np.ndarray,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray]:
    effect = np.empty((len(TARGET_FACTORS), len(TARGET_FACTORS)))
    for factor_index, factor in enumerate(TARGET_FACTORS):
        rows = development & (row_factors == factor)
        effect[factor_index] = np.mean(predictions[rows] * expected[rows, None], axis=0)
    scale = max(float(np.trace(effect.T @ effect) / len(TARGET_FACTORS)), 1e-12)
    transform = np.linalg.solve(
        effect.T @ effect + regularization * scale * np.eye(len(TARGET_FACTORS)), effect.T
    )
    return predictions @ transform, transform


def report(result: dict) -> str:
    test = result["test"]
    rescue = result["rescue"]["test"]
    lines = [
        "# Globally prompt-held-out intervention controls",
        "",
        f"- Probe training rows after excluding all rewritten prompts: {result['split']['probe_train_rows']:,}.",
        f"- Calibration rows: {result['split']['calibration_rows']:,}.",
        f"- Final intervention test rows: {test['rows']:,}.",
        f"- Calibrated original pass count: {test['pass_count']}/5.",
        f"- Globally held-out frozen rescue pass count: {rescue['pass_count']}/5.",
        "",
        "| Factor | G acc. | O acc. | G med/mean | O med/mean | Agreement | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for factor in TARGET_FACTORS:
        values = test["factors"][factor]
        lines.append(
            f"| {factor} | {values['gemma_accuracy']:.3f} | {values['offset_accuracy']:.3f} | "
            f"{values['gemma_selectivity']['mean_selectivity']:.2f} | "
            f"{values['offset_selectivity']['mean_selectivity']:.2f} | "
            f"{values['cross_backbone_agreement']:.3f} | "
            f"{'Yes' if values['passes_original_gate'] else 'No'} |"
        )
    lines.extend(
        [
            "",
            "All effects are divided by each probe's non-intervention calibration standard deviation. Confidence intervals and alternative selectivity denominators are stored in the JSON result.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.rewrites)
    frame, _, _ = build_frame()
    targets, available = load_labels(args.labels, len(frame))
    rewritten_prompts = {row["prompt"] for row in rows}
    prompt = frame["prompt"].to_numpy()
    split = frame["split"].to_numpy()
    train = (split == "train") & available & ~np.isin(prompt, list(rewritten_prompts))
    calibration = (split == "val") & available & ~np.isin(prompt, list(rewritten_prompts))
    strength = frame["strength"].to_numpy()
    pca_train = train & (strength != 0)
    preference_sign = np.where(strength > 0, 1.0, -1.0)

    gemma, gemma_scale, gemma_metadata = fit_predictions(
        args.gemma_preference,
        args.gemma_counterfactual,
        train,
        pca_train,
        calibration,
        preference_sign,
        targets,
        args.components,
        args.seed,
        args.jobs,
        args.gemma_components,
    )
    offset, offset_scale, offset_metadata = fit_predictions(
        args.offset_preference,
        args.offset_counterfactual,
        train,
        pca_train,
        calibration,
        preference_sign,
        targets,
        args.components,
        args.seed,
        args.jobs,
        args.offset_components,
    )

    row_factors = np.array([row["factor"] for row in rows])
    directions = np.array([row["direction"] for row in rows])
    expected = np.where(directions == "improve", 1.0, -1.0)
    rewrite_prompts = np.array([row["prompt"] for row in rows])
    strata = np.array([f"{factor}:{direction}" for factor, direction in zip(row_factors, directions)])
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=args.seed)
    development_rows, test_rows = next(
        splitter.split(np.zeros(len(rows)), strata, groups=rewrite_prompts)
    )
    development = np.zeros(len(rows), dtype=bool)
    test = np.zeros(len(rows), dtype=bool)
    development[development_rows] = True
    test[test_rows] = True

    development_result = evaluate(
        gemma,
        offset,
        development,
        row_factors,
        expected,
        rewrite_prompts,
        args.bootstrap,
        args.seed,
    )
    test_result = evaluate(
        gemma,
        offset,
        test,
        row_factors,
        expected,
        rewrite_prompts,
        args.bootstrap,
        args.seed + 1_000,
    )

    rescue_candidates = []
    rotated = {}
    for regularization in LAMBDAS:
        gemma_rotated, gemma_transform = causal_rotation(
            gemma, development, row_factors, expected, regularization
        )
        offset_rotated, offset_transform = causal_rotation(
            offset, development, row_factors, expected, regularization
        )
        candidate = evaluate(
            gemma_rotated,
            offset_rotated,
            development,
            row_factors,
            expected,
            rewrite_prompts,
            args.bootstrap,
            args.seed + 2_000 + int(regularization * 100),
        )
        rescue_candidates.append(
            {
                "regularization": regularization,
                "pass_count": candidate["pass_count"],
                "clipped_gate_margin": candidate["clipped_gate_margin"],
            }
        )
        rotated[regularization] = (
            gemma_rotated,
            offset_rotated,
            gemma_transform,
            offset_transform,
            candidate,
        )
    winner = max(
        rescue_candidates, key=lambda item: (item["pass_count"], item["clipped_gate_margin"])
    )
    winner_values = rotated[winner["regularization"]]
    rescue_test = evaluate(
        winner_values[0],
        winner_values[1],
        test,
        row_factors,
        expected,
        rewrite_prompts,
        args.bootstrap,
        args.seed + 4_000,
    )

    result = {
        "split": {
            "probe_train_rows": int(train.sum()),
            "excluded_rewritten_prompts": len(rewritten_prompts),
            "calibration_rows": int(calibration.sum()),
            "development_rows": int(development.sum()),
            "test_rows": int(test.sum()),
        },
        "calibration_scale": {
            "gemma": dict(zip(TARGET_FACTORS, map(float, gemma_scale))),
            "offsetbias": dict(zip(TARGET_FACTORS, map(float, offset_scale))),
        },
        "metadata": {"gemma": gemma_metadata, "offsetbias": offset_metadata},
        "development": development_result,
        "test": test_result,
        "spillover": {
            "gemma": spillover(gemma, test, row_factors, expected),
            "offsetbias": spillover(offset, test, row_factors, expected),
        },
        "rescue": {
            "candidates": rescue_candidates,
            "winner": winner,
            "development": winner_values[4],
            "test": rescue_test,
            "gemma_transform": winner_values[2].tolist(),
            "offset_transform": winner_values[3].tolist(),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "intervention_controls.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "intervention_predictions.npz",
        gemma=gemma,
        offsetbias=offset,
        development=development,
        test=test,
        factors=row_factors,
        expected=expected,
        prompts=rewrite_prompts,
        gemma_rescue=winner_values[0],
        offsetbias_rescue=winner_values[1],
    )
    text = report(result)
    (args.output_dir / "intervention_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
