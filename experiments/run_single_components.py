"""Direct single-axis analysis of the original, frozen top-50 DRM basis."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from experiments.run_basis_controls import (
        frame_labels, load_preference, model_root, select_single, fit_ridge,
        metrics, correlation_intervals, write_json, MODELS, digest,
    )
except ModuleNotFoundError:
    from run_basis_controls import (
        frame_labels, load_preference, model_root, select_single, fit_ridge,
        metrics, correlation_intervals, write_json, MODELS, digest,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--semantic", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Defaults to generated/rationale-factor-labels.jsonl next to the artifact directory")
    args = parser.parse_args()
    if args.labels is None:
        args.labels = args.root.parent / "generated/rationale-factor-labels.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)
    frame, labels, available, train, test = frame_labels(args)
    previous = np.load(args.semantic / "semantic_predictions.npz")
    np.testing.assert_array_equal(np.flatnonzero(test), previous["validation_indices"])
    fit, select = previous["inner_fit_indices"], previous["inner_selection_indices"]
    assert np.all(train[fit]) and np.all(train[select])
    result = {"components": 50, "basis": "Original frozen DRM-mixture PCA", "script_sha256": digest(__file__), "models": {}}
    arrays = {"gold": labels[test], "validation_indices": np.flatnonzero(test)}
    for model in ["gemma", "llama"]:
        delta = load_preference(args, model, len(frame))
        path = model_root(args, model) / "results/drm_components.npz"
        basis = np.load(path)["components"][:50]
        features = delta @ basis.T
        indices, signs = select_single(features, labels, fit, select)
        single = features[test][:, indices] * signs
        multi = fit_ridge(features, labels, train, test)
        arrays[f"{model}_single"], arrays[f"{model}_multi"] = single, multi
        values = {"model": MODELS[model], "basis_path": str(path), "basis_sha256": digest(path),
                  "selected_pc_zero_based": indices.tolist(), "selected_sign": signs.tolist(),
                  "single": metrics(labels[test], single), "multi": metrics(labels[test], multi),
                  "single_ci95": correlation_intervals(labels[test], single, frame.loc[test, "prompt"].to_numpy(), 1000, 42), "controls": {}}
        for kind in ["rotated", "random_full_space"]:
            predictions, summaries = [], []
            for seed in range(10):
                rng = np.random.default_rng(1000 + seed)
                if kind == "rotated":
                    control = features @ np.linalg.qr(rng.normal(size=(50, 50)))[0]
                else:
                    control = delta @ np.linalg.qr(rng.normal(size=(delta.shape[1], 50)))[0]
                ids, orientation = select_single(control, labels, fit, select)
                pred = control[test][:, ids] * orientation
                predictions.append(pred)
                summaries.append(metrics(labels[test], pred))
            arrays[f"{model}_{kind}"] = np.stack(predictions)
            values["controls"][kind] = {"replicates": summaries,
                "mean_macro_all": float(np.mean([s["macro_all"] for s in summaries])),
                "mean_macro_validated": float(np.mean([s["macro_validated"] for s in summaries]))}
        result["models"][model] = values
        print(model, "single", values["single"]["macro_validated"], "multi", values["multi"]["macro_validated"], flush=True)
    write_json(args.output / "source_axes.json", result)
    np.savez_compressed(args.output / "source_axes_predictions.npz", **arrays)


if __name__ == "__main__":
    main()
