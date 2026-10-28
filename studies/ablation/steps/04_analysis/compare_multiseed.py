#!/usr/bin/env python3
"""Summarize matched ablation runs across training seeds 42, 123, and 2024."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


VARIANTS = ("full", "no_graph", "no_pharmacophore", "no_mutation")
METRICS = ("rmse", "mae", "r2", "spearman")


def evaluation_dir(outputs: Path, variant: str, seed: int) -> Path:
    if seed == 42:
        return outputs / variant / "scaffold_seed42" / "evaluation"
    return outputs / variant / "scaffold_seed42" / f"train_seed{seed}" / "evaluation"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", default="ablation_study/outputs")
    parser.add_argument("--output_dir", default="ablation_study/outputs/multiseed_comparison")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    args = parser.parse_args()

    outputs = Path(args.outputs_dir)
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        for variant in VARIANTS:
            path = evaluation_dir(outputs, variant, seed) / "metrics.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing evaluation for {variant}, training seed {seed}: {path}")
            row = pd.read_csv(path).iloc[0].to_dict()
            rows.append({"training_seed": seed, "variant": variant, **row})

    per_seed = pd.DataFrame(rows)[["training_seed", "variant", *METRICS]]
    per_seed.to_csv(destination / "per_seed_metrics.csv", index=False)

    summary_rows = []
    for variant, group in per_seed.groupby("variant", sort=False):
        row = {"variant": variant, "n_seeds": len(group)}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(destination / "mean_sd_summary.csv", index=False)

    full = per_seed.loc[per_seed["variant"] == "full", ["training_seed", *METRICS]]
    delta_rows = []
    for variant in VARIANTS[1:]:
        ablated = per_seed.loc[per_seed["variant"] == variant, ["training_seed", *METRICS]]
        paired = full.merge(ablated, on="training_seed", suffixes=("_full", "_ablated"), validate="one_to_one")
        for _, row in paired.iterrows():
            delta_rows.append(
                {
                    "training_seed": int(row["training_seed"]),
                    "variant": variant,
                    **{f"delta_{m}_vs_full": row[f"{m}_ablated"] - row[f"{m}_full"] for m in METRICS},
                }
            )
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(destination / "paired_seed_deltas.csv", index=False)

    delta_summary_rows = []
    for variant, group in deltas.groupby("variant", sort=False):
        row = {"variant": variant, "n_seeds": len(group)}
        for metric in METRICS:
            column = f"delta_{metric}_vs_full"
            row[f"{column}_mean"] = group[column].mean()
            row[f"{column}_sd"] = group[column].std(ddof=1)
            if metric in ("rmse", "mae"):
                row[f"seeds_worse_than_full_{metric}"] = int((group[column] > 0).sum())
        delta_summary_rows.append(row)
    delta_summary = pd.DataFrame(delta_summary_rows)
    delta_summary.to_csv(destination / "paired_delta_summary.csv", index=False)

    print("Mean and standard deviation across training seeds")
    print(summary.to_string(index=False))
    print("\nMatched change from the full model")
    print(delta_summary.to_string(index=False))
    print(f"\nSaved multi-seed results to {destination}")


if __name__ == "__main__":
    main()

