#!/usr/bin/env python3
"""Detailed analysis of a completed seed-42 scaffold ablation study."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
DESTINATION = OUTPUTS / "comparison"
DESTINATION.mkdir(parents=True, exist_ok=True)
VARIANTS = ("full", "no_graph", "no_pharmacophore", "no_mutation")


def metrics(y, pred):
    residual = pred - y
    ss_res = np.sum(residual**2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "n": len(y),
        "rmse": np.sqrt(np.mean(residual**2)),
        "mae": np.mean(np.abs(residual)),
        "r2": 1 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan,
        "bias": np.mean(residual),
        "median_absolute_error": np.median(np.abs(residual)),
        "within_0.5": np.mean(np.abs(residual) <= 0.5),
        "within_1.0": np.mean(np.abs(residual) <= 1.0),
    }


def markdown(frame):
    def value(item):
        if pd.isna(item):
            return ""
        if isinstance(item, (float, np.floating)):
            return f"{item:.4f}"
        return str(item).replace("|", "\\|")

    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    rows.extend("| " + " | ".join(value(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


predictions = {
    variant: pd.read_csv(OUTPUTS / variant / "scaffold_seed42" / "evaluation" / "predictions.csv")
    for variant in VARIANTS
}

diagnostics = []
contexts = []
for variant, frame in predictions.items():
    y = frame["true_pIC50"].to_numpy(float)
    pred = frame["pred_pIC50"].to_numpy(float)
    diagnostics.append({"variant": variant, **metrics(y, pred)})
    for context, group in frame.groupby("context_label"):
        contexts.append(
            {
                "variant": variant,
                "context_label": context,
                **metrics(group["true_pIC50"].to_numpy(float), group["pred_pIC50"].to_numpy(float)),
            }
        )

diagnostics = pd.DataFrame(diagnostics)
contexts = pd.DataFrame(contexts)
diagnostics.to_csv(DESTINATION / "error_diagnostics.csv", index=False)
contexts.to_csv(DESTINATION / "context_comparison.csv", index=False)

summary = pd.read_csv(DESTINATION / "ablation_summary.csv")
summary["rmse_percent_change_vs_full"] = 100 * summary["delta_rmse_vs_full"] / summary.loc[0, "rmse"]
summary["mae_percent_change_vs_full"] = 100 * summary["delta_mae_vs_full"] / summary.loc[0, "mae"]

full_error = np.abs(predictions["full"]["pred_pIC50"] - predictions["full"]["true_pIC50"])
win_rows = []
for variant in VARIANTS[1:]:
    ablated_error = np.abs(predictions[variant]["pred_pIC50"] - predictions[variant]["true_pIC50"])
    win_rows.append(
        {
            "variant": variant,
            "full_lower_error_fraction": np.mean(full_error < ablated_error),
            "ablated_lower_error_fraction": np.mean(ablated_error < full_error),
            "equal_error_fraction": np.mean(np.isclose(full_error, ablated_error)),
        }
    )
wins = pd.DataFrame(win_rows)
wins.to_csv(DESTINATION / "per_record_wins.csv", index=False)

training = []
for variant in VARIANTS[1:]:
    base = OUTPUTS / variant / "scaffold_seed42"
    for stage, pattern in (("stage1", "*_training_log.csv"), ("stage2", "*_training_log.csv")):
        log = pd.read_csv(next((base / stage).glob(pattern)))
        best = log.loc[log["val_rmse"].idxmin()]
        training.append(
            {
                "variant": variant,
                "stage": stage,
                "epochs_run": len(log),
                "best_epoch": int(best["epoch"]),
                "best_val_rmse": best["val_rmse"],
                "best_val_mae": best["val_mae"],
                "best_val_r2": best["val_r2"],
                "best_val_spearman": best["val_spearman"],
            }
        )
training = pd.DataFrame(training)
training.to_csv(DESTINATION / "training_diagnostics.csv", index=False)

bootstrap = pd.read_csv(DESTINATION / "paired_bootstrap.csv")
report = [
    "# Completed EGFR-MAPGNN ablation analysis",
    "",
    "All variants use the same 126 seed-42 scaffold test records. Positive RMSE and MAE changes mean that removing the branch worsened performance.",
    "",
    "## Primary comparison",
    "",
    markdown(summary),
    "",
    "## Paired bootstrap intervals",
    "",
    markdown(bootstrap),
    "",
    "## Error diagnostics",
    "",
    markdown(diagnostics),
    "",
    "## Per-record comparison with the full model",
    "",
    markdown(wins),
    "",
    "## Training diagnostics",
    "",
    markdown(training),
    "",
    "## Mutation-context results",
    "",
    markdown(contexts),
]
(DESTINATION / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")

print(summary.to_string(index=False))
print("\nError diagnostics")
print(diagnostics.to_string(index=False))
print("\nPer-record wins")
print(wins.to_string(index=False))
print(f"\nSaved detailed analysis to {DESTINATION}")

