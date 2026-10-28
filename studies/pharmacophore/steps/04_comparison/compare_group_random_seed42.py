#!/usr/bin/env python3
"""Compare matched seed-42 group-random pharmacophore experiments."""

import argparse
from pathlib import Path

import pandas as pd


MODELS = ("full", "no_pharmacophore", "improved_a", "improved_b", "improved_c")
METRICS = ("rmse", "mae", "r2", "spearman")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--output_dir", default="pharmacophore_improvement/outputs/group_random_comparison")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    destination = root / args.output_dir
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    for model in MODELS:
        if model in ("full", "no_pharmacophore"):
            path = (
                root / "pharmacophore_improvement" / "outputs" / "controls" / model /
                "group_random_seed42" / "train_seed42" / "evaluation" / "metrics.csv"
            )
        else:
            path = (
                root / "pharmacophore_improvement" / "outputs" / model /
                "group_random_seed42" / "train_seed42" / "evaluation" / "metrics.csv"
            )
        if not path.exists():
            raise FileNotFoundError(f"Missing matched group-random metrics for {model}: {path}")
        values = pd.read_csv(path).iloc[0]
        rows.append({"model": model, **{metric: float(values[metric]) for metric in METRICS}})

    results = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    full = results.loc[results.model == "full"].iloc[0]
    no_pharm = results.loc[results.model == "no_pharmacophore"].iloc[0]
    for metric in METRICS:
        results[f"delta_{metric}_vs_full"] = results[metric] - full[metric]
        results[f"delta_{metric}_vs_no_pharmacophore"] = results[metric] - no_pharm[metric]
    results.to_csv(destination / "group_random_seed42_comparison.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
