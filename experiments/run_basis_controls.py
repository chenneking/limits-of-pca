"""Check PCA coordinates, compare fitted heads, and test in-domain bases."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit

try:
    from experiments.helpsteer import FACTOR_NAMES, build_frame, load_labels
    from experiments.run_semantic_identification_controls import fit_ridge, metrics, VALIDATED_FACTORS
    from experiments.run_intervention_identification_controls import (
        TARGET_FACTORS, fit_predictions, evaluate, spillover, selectivity_values, load_jsonl,
    )
    from experiments.run_adaptation_subspace_controls import (
        benchmark_data, support_splits, signed_scores, tta_correctness, macro_accuracy,
    )
except ModuleNotFoundError:
    from helpsteer import FACTOR_NAMES, build_frame, load_labels
    from run_semantic_identification_controls import fit_ridge, metrics, VALIDATED_FACTORS
    from run_intervention_identification_controls import (
        TARGET_FACTORS, fit_predictions, evaluate, spillover, selectivity_values, load_jsonl,
    )
    from run_adaptation_subspace_controls import (
        benchmark_data, support_splits, signed_scores, tta_correctness, macro_accuracy,
    )

MODELS = {
    "gemma": "Ray2333/Gemma-2B-rewardmodel-baseline",
    "llama": "Ray2333/GRM-Llama3-8B-rewardmodel-ft",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def exact_dir(args):
    return args.root / "targeted-edits/sonnet"


def model_root(args, model):
    return args.root / "adaptation" / model


def preference_path(args, model):
    if model == "qwen":
        return args.root / "attribute-prediction/baselines/qwen_generic_embeddings.npz"
    return exact_dir(args) / f"{model}_preference.npz"


def load_preference(args, model, count):
    path = preference_path(args, model)
    with np.load(path) as archive:
        if str(archive["model"]) != MODELS[model]:
            raise ValueError(f"Wrong model at {path}: {archive['model']}")
        emb = archive["embeddings"].astype(np.float32)
        if emb.shape[:2] != (count, 2) or not np.isfinite(emb).all():
            raise ValueError(f"Invalid preference embeddings: {path}")
    return emb[:, 1] - emb[:, 0]


def frame_labels(args):
    frame, _, _ = build_frame()
    labels, available = load_labels(args.labels, len(frame))
    train = (frame["split"].to_numpy() == "train") & available
    test = (frame["split"].to_numpy() == "val") & available
    prompts = frame["prompt"].to_numpy()
    assert not set(prompts[train]) & set(prompts[test])
    assert np.isfinite(labels[available]).all()
    return frame, labels, available, train, test


def correlations(x, y):
    """All feature/target Spearman correlations; constant columns map to zero."""
    x = rankdata(x, axis=0).astype(float)
    y = rankdata(y, axis=0).astype(float)
    x -= x.mean(0)
    y -= y.mean(0)
    denom = np.linalg.norm(x, axis=0)[:, None] * np.linalg.norm(y, axis=0)[None, :]
    return (x.T @ y) / np.maximum(denom, 1e-12)


def select_single(features, labels, fit, select):
    signs = np.where(correlations(features[fit], labels[fit]) >= 0, 1.0, -1.0)
    scores = correlations(features[select], labels[select]) * signs
    indices = np.argmax(scores, axis=0)
    chosen_signs = signs[indices, np.arange(labels.shape[1])]
    return indices, chosen_signs


def correlation_intervals(gold, prediction, prompts, repetitions, seed):
    """Cluster bootstrap recalculates Spearman ranks in each sample."""
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(prompts, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    values = []
    for _ in range(repetitions):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        values.append(np.diag(correlations(prediction[idx], gold[idx])))
    values = np.asarray(values)
    nine = [FACTOR_NAMES.index(name) for name in VALIDATED_FACTORS]
    return {
        "per_factor": dict(zip(FACTOR_NAMES, np.quantile(values, [.025, .975], axis=0).T.tolist())),
        "macro_all": np.quantile(values.mean(1), [.025, .975]).tolist(),
        "macro_validated": np.quantile(values[:, nine].mean(1), [.025, .975]).tolist(),
    }


def preflight(args):
    frame, labels, available, train, test = frame_labels(args)
    files = [args.labels] + [Path(__file__).resolve().parents[1] / "data/raw/preference.jsonl.gz"]
    metadata = {}
    rewrite_path = args.root.parent / "generated/sonnet-rewrites.jsonl"
    rows = load_jsonl(rewrite_path)
    ids = np.array([row["request_id"] for row in rows])
    files.append(rewrite_path)
    for model in MODELS:
        path = preference_path(args, model)
        delta = load_preference(args, model, len(frame))
        with np.load(path) as archive:
            metadata[model] = {"model": str(archive["model"]), "shape": list(archive["embeddings"].shape),
                               "max_length": int(archive["max_length"]), "keys": archive.files}
        files.append(path)
        del delta
        if model == "qwen":
            continue
        counter = exact_dir(args) / f"{model}_counterfactual.npz"
        with np.load(counter) as archive:
            assert str(archive["model"]) == MODELS[model]
            assert np.array_equal(archive["request_ids"], ids)
            assert archive["embeddings"].shape[:2] == (len(rows), 2)
        files.append(counter)
        files.append(model_root(args, model) / "results/drm_components.npz")
        for benchmark in ["rewardbench", "rpr"]:
            root = model_root(args, model) / benchmark
            manifest = json.loads((root / "manifest.json").read_text())
            progress = json.loads((root / "progress.json").read_text())
            assert manifest["model"] == MODELS[model]
            assert progress["completed_rows"] == manifest["rows"]
            emb, preferred, category, names = benchmark_data(model_root(args, model), benchmark)
            scores = np.load(root / "scores.npy")
            assert scores.shape == emb.shape[:2] and np.isfinite(scores).all()
            files.extend(root / name for name in ["embeddings.npy", "scores.npy", "labels.npz", "manifest.json"])
    frozen = exact_dir(args) / "intervention_predictions.npz"
    with np.load(frozen) as archive:
        assert np.array_equal(archive["prompts"], np.array([r["prompt"] for r in rows]))
        assert not set(archive["prompts"][archive["development"]]) & set(archive["prompts"][archive["test"]])
    files.append(frozen)
    inventory = [{"path": str(p), "bytes": p.stat().st_size, "sha256": digest(p)} for p in files]
    result = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "sklearn": sklearn.__version__, "rows": len(frame), "train": int(train.sum()),
              "validation": int(test.sum()), "models": metadata, "inputs": inventory,
              "limitation": "Preference caches lack per-row IDs/input fingerprints; alignment follows the extractor's unchanged raw-file order and matching row counts. Rewrite request IDs are explicitly verified."}
    write_json(args.output / "inputs.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}), flush=True)


def semantic(args):
    frame, labels, available, train, test = frame_labels(args)
    prompts = frame["prompt"].to_numpy()
    strength = frame["strength"].to_numpy()
    fit_rows = train & (strength != 0)
    orientation = np.where(strength > 0, 1., -1.)
    train_indices = np.flatnonzero(train)
    inner_fit, inner_select = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(train_indices, groups=prompts[train]))
    fit = train_indices[inner_fit]
    select = train_indices[inner_select]
    arrays = {"gold": labels[test], "validation_indices": np.flatnonzero(test),
              "prompt_groups": np.unique(prompts[test], return_inverse=True)[1],
              "inner_fit_indices": fit, "inner_selection_indices": select}
    result = {"components": 128, "train_rows": int(train.sum()), "test_rows": int(test.sum()),
              "single_pc_protocol": "PCA fit on outer training only; PC sign from inner-fit labels; PC chosen by signed Spearman on inner-selection prompts; frozen outer evaluation. Stability conditions on this fixed PCA basis.",
              "methods": {}, "single_pc": {}}
    for model in MODELS:
        delta = load_preference(args, model, len(frame))
        print(f"semantic {model}: fitting in-domain PCA", flush=True)
        variants = ["preferred", "unoriented", "random_sign"] if model != "qwen" else ["preferred"]
        for variant in variants:
            signs = orientation if variant == "preferred" else np.ones(len(frame))
            if variant == "random_sign":
                signs = np.random.default_rng(42).choice([-1., 1.], size=len(frame))
            pca = PCA(n_components=128, svd_solver="randomized", random_state=42).fit(delta[fit_rows] * signs[fit_rows, None])
            features = delta @ pca.components_.T
            prediction = fit_ridge(features, labels, train, test)
            key = f"{model}_{variant}"
            arrays[key] = prediction
            result["methods"][key] = {"model": MODELS[model], **metrics(labels[test], prediction),
                                       "ci95": correlation_intervals(labels[test], prediction, prompts[test], args.bootstrap, 42)}
            print(key, result["methods"][key]["macro_validated"], flush=True)
            if variant != "preferred" or model == "qwen":
                continue
            selected, signs_selected = select_single(features, labels, fit, select)
            single = features[test][:, selected] * signs_selected
            arrays[f"{model}_single"] = single
            stability = []
            for seed in range(20):
                _, selection = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=100 + seed).split(train_indices, groups=prompts[train]))
                sel = train_indices[selection]
                fitting = np.setdiff1d(train_indices, sel)
                ids, _ = select_single(features, labels, fitting, sel)
                stability.append(ids)
            item = {**metrics(labels[test], single), "selected_pc_zero_based": selected.tolist(),
                    "selected_sign": signs_selected.tolist(), "stability_selections": np.asarray(stability).tolist(),
                    "same_pc_frequency": (np.asarray(stability) == selected).mean(0).tolist(),
                    "ci95": correlation_intervals(labels[test], single, prompts[test], args.bootstrap, 42),
                    "controls": {}}
            for kind in ["rotated", "random_full_space"]:
                control_metrics, control_predictions = [], []
                for seed in range(args.controls):
                    rng = np.random.default_rng(1000 + seed)
                    if kind == "rotated":
                        rotation = np.linalg.qr(rng.normal(size=(128, 128)))[0]
                        control = features @ rotation
                    else:
                        basis = np.linalg.qr(rng.normal(size=(delta.shape[1], 128)))[0]
                        control = delta @ basis
                    ids, chosen_sign = select_single(control, labels, fit, select)
                    pred = control[test][:, ids] * chosen_sign
                    control_predictions.append(pred)
                    control_metrics.append(metrics(labels[test], pred))
                arrays[f"{model}_{kind}_single"] = np.stack(control_predictions)
                item["controls"][kind] = {"replicates": control_metrics,
                    "mean_macro_all": float(np.mean([m["macro_all"] for m in control_metrics])),
                    "mean_macro_validated": float(np.mean([m["macro_validated"] for m in control_metrics]))}
            result["single_pc"][model] = item
            np.savez_compressed(args.output / f"{model}_semantic_basis.npz", components=pca.components_, model=MODELS[model])
        write_json(args.output / "semantic.json", result)
        np.savez_compressed(args.output / "semantic_predictions.npz", **arrays)
    print("semantic complete", flush=True)


def intervention(args):
    frame, labels, available, train, calibration = frame_labels(args)
    rows = load_jsonl(args.root.parent / "generated/sonnet-rewrites.jsonl")
    frozen = np.load(exact_dir(args) / "intervention_predictions.npz")
    prompts = np.array([row["prompt"] for row in rows])
    assert np.array_equal(prompts, frozen["prompts"])
    rewritten = np.isin(frame["prompt"].to_numpy(), prompts)
    train &= ~rewritten
    calibration &= ~rewritten
    strength = frame["strength"].to_numpy()
    pca_train = train & (strength != 0)
    signs = np.where(strength > 0, 1., -1.)
    factors = np.array([row["factor"] for row in rows])
    expected = np.where(np.array([row["direction"] for row in rows]) == "improve", 1., -1.)
    test = frozen["test"]
    result = {"train_rows": int(train.sum()), "calibration_rows": int(calibration.sum()),
              "test_rows": int(test.sum()), "components": 50, "models": {}, "evaluations": {}, "paired_differences": {}}
    predictions = {}
    for model in ["gemma", "llama"]:
        delta = load_preference(args, model, len(frame))
        pca = PCA(n_components=50, svd_solver="randomized", random_state=42).fit(delta[pca_train] * signs[pca_train, None])
        local_path = args.output / f"{model}_target_basis.npz"
        np.savez_compressed(local_path, components=pca.components_, explained_variance_ratio=pca.explained_variance_ratio_)
        source_path = model_root(args, model) / "results/drm_components.npz"
        source = np.load(source_path)["components"][:50]
        singular = np.linalg.svd(source @ pca.components_.T, compute_uv=False)
        heldout = delta[calibration] - delta[calibration].mean(0)
        total = float(np.square(heldout).sum())
        details = {"model": MODELS[model], "principal_angle_cosines": singular.tolist(),
                   "mean_cosine": float(singular.mean()), "mean_squared_cosine": float(np.square(singular).mean()),
                   "heldout_target_variance_captured": {"source": float(np.square(heldout @ source.T).sum() / total),
                                                       "target": float(np.square(heldout @ pca.components_.T).sum() / total)}, "probes": {}}
        for basis_name, path in [("source", source_path), ("target", local_path)]:
            print(f"intervention {model} {basis_name}: fitting probes", flush=True)
            effects, scale, meta = fit_predictions(preference_path(args, model), exact_dir(args) / f"{model}_counterfactual.npz",
                train, pca_train, calibration, signs, labels, 50, 42, args.jobs, path)
            key = f"{model}_{basis_name}"
            predictions[key] = effects
            details["probes"][basis_name] = {"metadata": meta, "calibration_scale": scale.tolist()}
            if basis_name == "source":
                old = frozen["gemma" if model == "gemma" else "offsetbias"]
                details["source_reproduction_max_abs_difference"] = float(np.max(np.abs(effects - old)))
        result["models"][model] = details
        np.savez_compressed(args.output / "intervention_predictions.npz", test=test, prompts=prompts, factors=factors, expected=expected, **predictions)
        write_json(args.output / "intervention.json", result)
    for basis_name in ["source", "target"]:
        gemma, llama = predictions[f"gemma_{basis_name}"], predictions[f"llama_{basis_name}"]
        result["evaluations"][basis_name] = evaluate(gemma, llama, test, factors, expected, prompts, args.bootstrap, 1042)
        result["evaluations"][basis_name]["spillover"] = {"gemma": spillover(gemma, test, factors, expected), "llama": spillover(llama, test, factors, expected)}
    for model in ["gemma", "llama"]:
        result["paired_differences"][model] = {}
        for i, factor in enumerate(TARGET_FACTORS):
            mask = test & (factors == factor)
            first = predictions[f"{model}_target"][mask] * expected[mask, None]
            second = predictions[f"{model}_source"][mask] * expected[mask, None]
            unique, inverse = np.unique(prompts[mask], return_inverse=True)
            groups = [np.flatnonzero(inverse == j) for j in range(len(unique))]
            rng = np.random.default_rng(42 + i)
            diffs = []
            for _ in range(args.bootstrap):
                idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
                diffs.append([float(np.mean(first[idx, i] > 0) - np.mean(second[idx, i] > 0)),
                    selectivity_values(first[idx], i)["mean_selectivity"] - selectivity_values(second[idx], i)["mean_selectivity"]])
            result["paired_differences"][model][factor] = {"target_minus_source_ci95": np.quantile(diffs, [.025, .975], axis=0).T.tolist(), "metrics": ["direction_accuracy", "selectivity"]}
    write_json(args.output / "intervention.json", result)
    print("intervention complete", flush=True)


def fit_pairwise_head(preferred_delta, regularization=1.):
    """Ridge-penalized mean Bradley-Terry loss, no intercept, support-only scale.

    Optimize in the support row span, exactly equivalent to the full-space optimum.
    """
    x = np.asarray(preferred_delta, dtype=float)
    scale = max(float(np.sqrt(np.square(x).sum(1).mean())), 1e-12)
    x = x / scale
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    design = u * s
    def objective(w):
        margins = design @ w
        return float(np.logaddexp(0., -margins).mean() + .5 * regularization * (w @ w))
    def jac(w):
        return -design.T @ expit(-design @ w) / len(x) + regularization * w
    def hess(w):
        prob = expit(design @ w)
        return (design.T * (prob * (1 - prob))) @ design / len(x) + regularization * np.eye(len(s))
    result = minimize(objective, np.zeros(len(s)), jac=jac, hess=hess, method="trust-exact", options={"gtol": 1e-8})
    if np.linalg.norm(jac(result.x)) > 1e-6:
        raise RuntimeError(f"Pairwise head did not converge: {result.message}")
    return (vt.T @ result.x) / scale


def baseline_correctness(features, preferred, category, supports, regularization):
    delta = np.asarray(features[:, 0], dtype=float) - np.asarray(features[:, 1], dtype=float)
    orientation = np.where(preferred == 0, 1., -1.)
    correct = np.full((len(supports), len(features)), np.nan)
    for draw, support in enumerate(supports):
        for item, indices in support.items():
            query = np.flatnonzero((category == item) & ~np.isin(np.arange(len(category)), indices))
            head = fit_pairwise_head(delta[indices] * orientation[indices, None], regularization)
            margins = delta[query] @ head
            chosen = np.where(margins >= 0, 0, 1)
            correct[draw, query] = chosen == preferred[query]
    return correct


def paired_accuracy_ci(first, second, category, repetitions, seed):
    assert np.array_equal(np.isnan(first), np.isnan(second))
    difference = first - second
    groups = [np.flatnonzero(category == c) for c in np.unique(category)]
    rng = np.random.default_rng(seed)
    fixed, varying = [], []
    for _ in range(repetitions):
        draws = rng.integers(0, len(first), len(first))
        values = []
        for group in groups:
            indices = rng.choice(group, size=len(group), replace=True)
            values.append(float(np.nanmean(difference[draws][:, indices])))
        fixed.append(np.mean(values))
        varying.append(np.mean(np.asarray(values)[rng.integers(0, len(values), len(values))]))
    return {"fixed_category_ci95": np.quantile(fixed, [.025, .975]).tolist(),
            "category_resampled_ci95": np.quantile(varying, [.025, .975]).tolist()}


def adaptation(args):
    result = {"support_draws": 100, "primary_regularization": 1., "sensitivity_regularization": [.1, 10.],
              "head_objective": "mean softplus(-preferred_margin) + lambda/2 * ||w||^2; no intercept; differences scaled by support RMS norm; zero initialization; all hyperparameters fixed before query evaluation",
              "results": {}}
    for model in ["gemma", "llama"]:
        root = model_root(args, model)
        basis = np.load(root / "results/drm_components.npz")["components"][:50]
        for benchmark in ["rewardbench", "rpr"]:
            emb, preferred, category, names = benchmark_data(root, benchmark)
            supports = support_splits(category, 5 if benchmark == "rpr" else 15, 100)
            coordinates = np.asarray(emb, dtype=np.float32) @ basis.T
            drm = tta_correctness(signed_scores(coordinates), preferred, category, supports)
            raw_scores = np.load(root / benchmark / "scores.npy")
            frozen = np.broadcast_to((np.argmax(raw_scores, axis=1) == preferred)[None, :], drm.shape).astype(float).copy()
            frozen[np.isnan(drm)] = np.nan
            arrays = {"drm": drm, "original_head": frozen, "category": category, "preferred": preferred}
            summaries = {"drm": {"accuracy": macro_accuracy(drm, category)},
                         "original_head": {"accuracy": macro_accuracy(frozen, category), "drm_minus_baseline": macro_accuracy(drm, category) - macro_accuracy(frozen, category),
                                           **paired_accuracy_ci(drm, frozen, category, args.bootstrap, 42)}}
            for name, features in [("raw", emb), ("pca50", coordinates)]:
                for regularization in [1., .1, 10.]:
                    key = f"linear_{name}_lambda{regularization:g}"
                    print(f"adaptation {model} {benchmark} {key}", flush=True)
                    correct = baseline_correctness(features, preferred, category, supports, regularization)
                    assert np.array_equal(np.isnan(correct), np.isnan(drm))
                    arrays[key] = correct
                    summaries[key] = {"accuracy": macro_accuracy(correct, category),
                        "accuracy_by_category": {str(label): float(np.nanmean(correct[:, category == i])) for i, label in enumerate(names)},
                        "drm_minus_baseline": macro_accuracy(drm, category) - macro_accuracy(correct, category),
                        **paired_accuracy_ci(drm, correct, category, args.bootstrap, 42)}
            key = f"{model}_{benchmark}"
            np.savez_compressed(args.output / f"{key}_predictions.npz", **arrays)
            result["results"][key] = {"model": MODELS[model], "rows": len(emb), "categories": [str(x) for x in names], "methods": summaries}
            write_json(args.output / "adaptation.json", result)
    print("adaptation complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preflight", "semantic", "intervention", "adaptation"])
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Defaults to generated/rationale-factor-labels.jsonl next to the artifact directory")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--controls", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.labels is None:
        args.labels = args.root.parent / "generated/rationale-factor-labels.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / f"{args.mode}_command.json", {"argv": sys.argv, "script_sha256": digest(__file__), "protocol_status": "Settings fixed before the run. The validation examples had been examined previously."})
    globals()[args.mode](args)


if __name__ == "__main__":
    main()
