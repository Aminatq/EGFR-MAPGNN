#!/usr/bin/env python3
"""Detailed multi-seed analysis for the fixed scaffold test set."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
DEST = OUTPUTS / "multiseed_comparison"
DEST.mkdir(parents=True, exist_ok=True)
VARIANTS = ("full", "no_graph", "no_pharmacophore", "no_mutation")
SEEDS = (42, 123, 2024)
METRICS = ("rmse", "mae", "r2", "spearman")


def evaluation_dir(variant, seed):
    base = OUTPUTS / variant / "scaffold_seed42"
    return base / "evaluation" if seed == 42 else base / f"train_seed{seed}" / "evaluation"


def metric_values(y, pred):
    residual = pred - y
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1 - np.sum(residual**2) / ss_tot),
        "spearman": float(pd.Series(y).rank().corr(pd.Series(pred).rank())),
        "bias": float(np.mean(residual)),
    }


def load_predictions():
    loaded = {}
    reference = None
    identity = ["compound_id", "context_label", "true_pIC50"]
    for variant in VARIANTS:
        for seed in SEEDS:
            frame = pd.read_csv(evaluation_dir(variant, seed) / "predictions.csv").reset_index(drop=True)
            if reference is None:
                reference = frame[identity].copy()
            elif not reference.equals(frame[identity]):
                raise ValueError(f"Test rows differ for {variant}, seed {seed}")
            loaded[(variant, seed)] = frame
    return loaded, reference


def bootstrap_clustered(ensemble, reference, iterations=10000, random_seed=20260921):
    rng = np.random.default_rng(random_seed)
    compounds = reference["compound_id"].drop_duplicates().to_numpy()
    indices = {
        compound: np.flatnonzero(reference["compound_id"].to_numpy() == compound)
        for compound in compounds
    }
    y = reference["true_pIC50"].to_numpy(float)
    rows = []
    for variant in VARIANTS[1:]:
        samples = {metric: [] for metric in METRICS}
        for _ in range(iterations):
            chosen = rng.choice(compounds, size=len(compounds), replace=True)
            take = np.concatenate([indices[c] for c in chosen])
            full_metrics = metric_values(y[take], ensemble["full"][take])
            ablated_metrics = metric_values(y[take], ensemble[variant][take])
            for metric in METRICS:
                samples[metric].append(ablated_metrics[metric] - full_metrics[metric])
        row = {"variant": variant, "bootstrap_unit": "compound_id", "iterations": iterations}
        for metric, values in samples.items():
            values = np.asarray(values)
            row[f"delta_{metric}_low"] = np.nanpercentile(values, 2.5)
            row[f"delta_{metric}_high"] = np.nanpercentile(values, 97.5)
            row[f"prob_delta_{metric}_gt_0"] = np.nanmean(values > 0)
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(frame, decimals=4):
    def render(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{value:.{decimals}f}"
        return str(value).replace("|", "\\|")

    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines += ["| " + " | ".join(render(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def main():
    loaded, reference = load_predictions()
    y = reference["true_pIC50"].to_numpy(float)
    ensemble = {
        variant: np.mean(
            np.column_stack([loaded[(variant, seed)]["pred_pIC50"].to_numpy(float) for seed in SEEDS]), axis=1
        )
        for variant in VARIANTS
    }

    per_seed = pd.read_csv(DEST / "per_seed_metrics.csv")
    summary = pd.read_csv(DEST / "mean_sd_summary.csv")
    deltas = pd.read_csv(DEST / "paired_seed_deltas.csv")

    ensemble_rows = []
    full_metrics = metric_values(y, ensemble["full"])
    for variant in VARIANTS:
        values = metric_values(y, ensemble[variant])
        row = {"variant": variant, "n_records": len(y), **values}
        for metric in METRICS:
            row[f"delta_{metric}_vs_full"] = values[metric] - full_metrics[metric]
        ensemble_rows.append(row)
    ensemble_metrics = pd.DataFrame(ensemble_rows)
    ensemble_metrics.to_csv(DEST / "ensemble_metrics.csv", index=False)

    bootstrap = bootstrap_clustered(ensemble, reference)
    bootstrap.to_csv(DEST / "ensemble_cluster_bootstrap.csv", index=False)

    stability_rows = []
    for variant in VARIANTS:
        matrix = np.column_stack([loaded[(variant, seed)]["pred_pIC50"].to_numpy(float) for seed in SEEDS])
        sd = np.std(matrix, axis=1, ddof=1)
        stability_rows.append(
            {
                "variant": variant,
                "mean_record_prediction_sd": np.mean(sd),
                "median_record_prediction_sd": np.median(sd),
                "p90_record_prediction_sd": np.quantile(sd, 0.9),
            }
        )
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(DEST / "prediction_stability.csv", index=False)

    context_rows = []
    contexts = loaded[("full", 42)]["context_label"]
    for variant in VARIANTS:
        for context in contexts.drop_duplicates():
            mask = contexts.eq(context).to_numpy()
            context_rows.append(
                {
                    "variant": variant,
                    "context_label": context,
                    "n": int(mask.sum()),
                    **metric_values(y[mask], ensemble[variant][mask]),
                }
            )
    context_metrics = pd.DataFrame(context_rows)
    context_metrics.to_csv(DEST / "ensemble_context_metrics.csv", index=False)

    compact_summary = summary[["variant", "rmse_mean", "rmse_sd", "mae_mean", "mae_sd", "r2_mean", "r2_sd", "spearman_mean", "spearman_sd"]]
    compact_ensemble = ensemble_metrics[["variant", "rmse", "mae", "r2", "spearman", "delta_rmse_vs_full", "delta_mae_vs_full"]]
    compact_bootstrap = bootstrap[["variant", "delta_rmse_low", "delta_rmse_high", "prob_delta_rmse_gt_0", "delta_mae_low", "delta_mae_high", "prob_delta_mae_gt_0"]]

    report = [
        "# Multi-seed EGFR-MAPGNN ablation analysis",
        "",
        "## Design",
        "",
        "The analysis compares four architectures across training seeds 42, 123 and 2024. All runs use the same 126-record scaffold test set, so the seeds quantify optimization variability rather than data-split variability. Positive error deltas mean that an ablated model is worse than the full model.",
        "",
        "## Mean performance across seeds",
        "",
        md_table(compact_summary),
        "",
        "## Paired seed-level changes from the full model",
        "",
        md_table(deltas),
        "",
        "## Three-seed ensemble performance",
        "",
        "Predictions were averaged across the three training seeds for each architecture before calculating the metrics.",
        "",
        md_table(compact_ensemble),
        "",
        "## Compound-clustered bootstrap for ensemble differences",
        "",
        "Intervals were obtained by resampling unique compounds, preserving all mutation-context records for a sampled compound. This accounts for repeated contexts of the same molecule. The probability column is the fraction of bootstrap samples in which the ablated model had a larger error than the full model.",
        "",
        md_table(compact_bootstrap),
        "",
        "## Prediction stability across training seeds",
        "",
        md_table(stability),
        "",
        "## Interpretation",
        "",
        "- **Graph branch:** Removing the graph increased RMSE and MAE in all three matched seeds. The graph is the only branch with a directionally consistent benefit for the full model.",
        "- **Pharmacophore branch:** Removing the pharmacophore branch improved RMSE and MAE in all three seeds. Under the present descriptor, fusion architecture and training procedure, the 3D branch is detrimental rather than beneficial.",
        "- **Mutation branch:** Removing mutation inputs worsened error for seeds 42 and 123 but improved it for seed 2024. Its average contribution is small and seed-sensitive, so these experiments do not establish a robust overall benefit.",
        "- **Model selection:** The no-pharmacophore architecture has the best mean RMSE, MAE, R2 and Spearman correlation and is more stable than the full model. It is the evidence-supported primary architecture among those tested.",
        "- **Scope:** Only three optimization seeds and one fixed scaffold partition were evaluated. The compound-clustered bootstrap measures test-set sampling uncertainty, while the seed summary measures limited optimization variability; neither substitutes for additional independent scaffold splits.",
        "",
        "## Manuscript implication",
        "",
        "The current title and any claim that 3D pharmacophore fusion improves C797S potency prediction are not supported by this ablation. A defensible paper can present the pharmacophore branch as a tested hypothesis with a negative result, or redefine the final model as the graph-plus-mutation architecture and revise the title accordingly.",
    ]
    (DEST / "multiseed_analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    print(compact_summary.to_string(index=False))
    print("\nEnsemble metrics")
    print(compact_ensemble.to_string(index=False))
    print("\nCluster bootstrap")
    print(compact_bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
