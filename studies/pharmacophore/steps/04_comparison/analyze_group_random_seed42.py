#!/usr/bin/env python3
"""Detailed group-random seed-42 comparison with compound-clustered uncertainty."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "pharmacophore_improvement" / "outputs" / "group_random_comparison"
MODELS = ("full", "no_pharmacophore", "improved_a", "improved_b", "improved_c")


def prediction_path(name):
    if name in ("full", "no_pharmacophore"):
        return ROOT / "pharmacophore_improvement" / "outputs" / "controls" / name / "group_random_seed42" / "train_seed42" / "evaluation" / "predictions.csv"
    return ROOT / "pharmacophore_improvement" / "outputs" / name / "group_random_seed42" / "train_seed42" / "evaluation" / "predictions.csv"


def metrics(y, pred):
    residual = pred - y
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "rmse": np.sqrt(np.mean(residual**2)),
        "mae": np.mean(np.abs(residual)),
        "r2": 1 - np.sum(residual**2) / ss_tot,
        "spearman": pd.Series(y).rank().corr(pd.Series(pred).rank()),
        "bias": np.mean(residual),
        "median_absolute_error": np.median(np.abs(residual)),
        "within_0.5": np.mean(np.abs(residual) <= 0.5),
        "within_1.0": np.mean(np.abs(residual) <= 1.0),
    }


def md(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x) for x in row) + " |")
    return "\n".join(lines)


def main():
    frames = {name: pd.read_csv(prediction_path(name)).reset_index(drop=True) for name in MODELS}
    identity = ["compound_id", "context_label", "true_pIC50"]
    reference = frames["full"][identity]
    for name, frame in frames.items():
        if not reference.equals(frame[identity]):
            raise ValueError(f"Test rows do not align for {name}")

    y = reference.true_pIC50.to_numpy(float)
    preds = {name: frame.pred_pIC50.to_numpy(float) for name, frame in frames.items()}
    diagnostic_rows = [{"model": name, "n": len(y), **metrics(y, pred)} for name, pred in preds.items()]
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values("rmse")
    diagnostics.to_csv(DEST / "group_random_seed42_detailed_metrics.csv", index=False)

    compounds = reference.compound_id.drop_duplicates().to_numpy()
    compound_rows = reference.compound_id.to_numpy()
    indices = {cid: np.flatnonzero(compound_rows == cid) for cid in compounds}
    rng = np.random.default_rng(20260922)
    boot_rows = []
    for baseline in ("full", "no_pharmacophore"):
        for candidate in ("improved_a", "improved_b", "improved_c"):
            draws = {metric: [] for metric in ("rmse", "mae")}
            for _ in range(10000):
                selected = rng.choice(compounds, len(compounds), replace=True)
                take = np.concatenate([indices[cid] for cid in selected])
                y_take = y[take]
                baseline_error = preds[baseline][take] - y_take
                candidate_error = preds[candidate][take] - y_take
                draws["rmse"].append(
                    np.sqrt(np.mean(candidate_error**2)) - np.sqrt(np.mean(baseline_error**2))
                )
                draws["mae"].append(
                    np.mean(np.abs(candidate_error)) - np.mean(np.abs(baseline_error))
                )
            row = {"candidate": candidate, "baseline": baseline, "bootstrap_unit": "compound_id"}
            for metric, values in draws.items():
                values = np.asarray(values)
                row[f"delta_{metric}"] = metrics(y, preds[candidate])[metric] - metrics(y, preds[baseline])[metric]
                row[f"ci95_{metric}_low"] = np.percentile(values, 2.5)
                row[f"ci95_{metric}_high"] = np.percentile(values, 97.5)
                row[f"prob_candidate_worse_{metric}"] = np.mean(values > 0)
            boot_rows.append(row)
    bootstrap = pd.DataFrame(boot_rows)
    bootstrap.to_csv(DEST / "group_random_seed42_compound_bootstrap.csv", index=False)

    context_rows = []
    contexts = frames["full"].context_label
    for name in MODELS:
        for context in contexts.drop_duplicates():
            mask = contexts.eq(context).to_numpy()
            context_rows.append({"model": name, "context_label": context, "n": int(mask.sum()), **metrics(y[mask], preds[name][mask])})
    contexts_out = pd.DataFrame(context_rows)
    contexts_out.to_csv(DEST / "group_random_seed42_context_metrics.csv", index=False)

    training_rows = []
    for name in ("improved_a", "improved_b", "improved_c"):
        base = ROOT / "pharmacophore_improvement" / "outputs" / name / "group_random_seed42" / "train_seed42"
        for stage in ("stage1", "stage2"):
            log = pd.read_csv(next((base / stage).glob("*_training_log.csv")))
            best = log.loc[log.val_rmse.idxmin()]
            training_rows.append({
                "model": name, "stage": stage, "epochs_run": len(log), "best_epoch": int(best.epoch),
                "best_train_rmse": best.train_rmse, "best_val_rmse": best.val_rmse,
                "train_val_rmse_gap": best.val_rmse - best.train_rmse,
            })
    training = pd.DataFrame(training_rows)
    training.to_csv(DEST / "group_random_seed42_training_diagnostics.csv", index=False)

    compact_boot = bootstrap[["candidate", "baseline", "delta_rmse", "ci95_rmse_low", "ci95_rmse_high", "delta_mae", "ci95_mae_low", "ci95_mae_high"]]
    report = [
        "# Group-random seed-42 pharmacophore improvement analysis",
        "",
        "All five models were evaluated on the same compound-grouped random seed-42 C797S test records. Bootstrap intervals resample unique compounds and preserve all mutation contexts belonging to each sampled compound.",
        "",
        "## Test performance",
        "",
        md(diagnostics),
        "",
        "## Compound-clustered uncertainty",
        "",
        "Deltas are candidate minus baseline; negative RMSE or MAE values favor the candidate.",
        "",
        md(compact_boot),
        "",
        "## Training diagnostics",
        "",
        md(training),
        "",
        "## Interpretation",
        "",
        "- Improved A (standardization with the original 128-dimensional branch) achieved the best RMSE, MAE and R2 on this group-random test set and essentially tied the full model in Spearman correlation.",
        "- Improved B, which was the strongest pharmacophore design on the scaffold split, ranked last by RMSE here. The benefit of the smaller embedding is therefore not stable across split methods.",
        "- Improved C improved error relative to the full model but reduced rank correlation; the gate did not outperform standardization alone.",
        "- The reversal between scaffold and group-random rankings shows that model selection from one split is unreliable. Scaffold results remain the more stringent evidence for unseen-chemotype generalization.",
        "- A single optimization seed and one partition per method are insufficient for a definitive architecture claim. Additional split seeds should compare Improved A, Improved B and the no-pharmacophore control if resources permit.",
    ]
    (DEST / "group_random_seed42_detailed_analysis.md").write_text("\n".join(report), encoding="utf-8")
    print(diagnostics.to_string(index=False))
    print("\nBootstrap comparisons")
    print(compact_boot.to_string(index=False))
    print("\nTraining diagnostics")
    print(training.to_string(index=False))


if __name__ == "__main__":
    main()
