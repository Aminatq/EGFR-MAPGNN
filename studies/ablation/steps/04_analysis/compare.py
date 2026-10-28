#!/usr/bin/env python3
"""Create the final scaffold-split ablation comparison tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


VARIANTS = ("full", "no_graph", "no_pharmacophore", "no_mutation")


def paired_bootstrap(y, full_pred, ablated_pred, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    rmse_delta = np.empty(n_boot)
    mae_delta = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        full_error = full_pred[idx] - y[idx]
        ablated_error = ablated_pred[idx] - y[idx]
        rmse_delta[i] = np.sqrt(np.mean(ablated_error**2)) - np.sqrt(np.mean(full_error**2))
        mae_delta[i] = np.mean(np.abs(ablated_error)) - np.mean(np.abs(full_error))
    return {
        "rmse_ci95_low": np.quantile(rmse_delta, 0.025),
        "rmse_ci95_high": np.quantile(rmse_delta, 0.975),
        "mae_ci95_low": np.quantile(mae_delta, 0.025),
        "mae_ci95_high": np.quantile(mae_delta, 0.975),
    }


def with_match_key(frame):
    frame = frame.copy()
    key = ["compound_id", "context_label", "split"]
    frame["match_ordinal"] = frame.groupby(key, sort=False).cumcount()
    return frame, key + ["match_ordinal"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", default="ablation_study/outputs")
    parser.add_argument("--output_dir", default="ablation_study/outputs/comparison")
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs = Path(args.outputs_dir)
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    metrics = []
    predictions = {}
    for variant in VARIANTS:
        evaluation = outputs / variant / "scaffold_seed42" / "evaluation"
        metrics_path = evaluation / "metrics.csv"
        predictions_path = evaluation / "predictions.csv"
        if not metrics_path.exists() or not predictions_path.exists():
            raise FileNotFoundError(f"Missing completed evaluation for {variant}: {evaluation}")
        row = pd.read_csv(metrics_path).iloc[0].to_dict()
        row["variant"] = variant
        metrics.append(row)
        predictions[variant] = pd.read_csv(predictions_path)

    result = pd.DataFrame(metrics)
    result = result[["variant", "rmse", "mae", "r2", "spearman"]]
    baseline = result.loc[result["variant"] == "full"].iloc[0]
    result["delta_rmse_vs_full"] = result["rmse"] - baseline["rmse"]
    result["delta_mae_vs_full"] = result["mae"] - baseline["mae"]
    result["delta_r2_vs_full"] = result["r2"] - baseline["r2"]
    result["delta_spearman_vs_full"] = result["spearman"] - baseline["spearman"]
    result.to_csv(destination / "ablation_summary.csv", index=False)

    full, match_key = with_match_key(predictions["full"])
    uncertainty = []
    for variant in VARIANTS[1:]:
        ablated, _ = with_match_key(predictions[variant])
        paired = full[match_key + ["true_pIC50", "pred_pIC50"]].merge(
            ablated[match_key + ["true_pIC50", "pred_pIC50"]],
            on=match_key,
            suffixes=("_full", "_ablated"),
            validate="one_to_one",
        )
        if len(paired) != len(full) or not np.allclose(
            paired["true_pIC50_full"], paired["true_pIC50_ablated"], atol=1e-5
        ):
            raise RuntimeError(f"Test rows do not align for {variant}")
        y = paired["true_pIC50_full"].to_numpy(float)
        full_pred = paired["pred_pIC50_full"].to_numpy(float)
        ablated_pred = paired["pred_pIC50_ablated"].to_numpy(float)
        ci = paired_bootstrap(y, full_pred, ablated_pred, args.bootstrap_samples, args.seed)
        uncertainty.append({"variant": variant, "n": len(paired), **ci})

    pd.DataFrame(uncertainty).to_csv(destination / "paired_bootstrap.csv", index=False)
    print(result.to_string(index=False))
    print(f"\nSaved comparison files to {destination}")


if __name__ == "__main__":
    main()

