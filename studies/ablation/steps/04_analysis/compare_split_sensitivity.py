#!/usr/bin/env python3
"""Compare full and leave-one-branch-out models across six data partitions."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
OUT = ROOT / "outputs"
DEST = OUT / "split_sensitivity_comparison"
VARIANTS = ("full", "no_graph", "no_pharmacophore", "no_mutation")
METHODS = ("scaffold", "group_random")
SEEDS = (42, 123, 2024)
METRICS = ("rmse", "mae", "r2", "spearman")


def full_metrics(method, seed):
    if method == "scaffold" and seed == 42:
        return OUT / "full/scaffold_seed42/evaluation/metrics.csv"
    if method == "group_random" and seed == 42:
        return PROJECT / "pharmacophore_improvement/outputs/controls/full/group_random_seed42/train_seed42/evaluation/metrics.csv"
    return PROJECT / f"studies/data_split_sensitivity/outputs/main_full/{method}_seed{seed}/train_seed42/evaluation/metrics.csv"


def ablated_metrics(variant, method, seed):
    if method == "scaffold" and seed == 42:
        return OUT / f"{variant}/scaffold_seed42/evaluation/metrics.csv"
    return OUT / f"split_sensitivity/{variant}/{method}_seed{seed}/train_seed42/evaluation/metrics.csv"


def main():
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            for variant in VARIANTS:
                path = full_metrics(method, seed) if variant == "full" else ablated_metrics(variant, method, seed)
                if not path.exists():
                    raise FileNotFoundError(f"Missing {variant}, {method}, split seed {seed}: {path}")
                metric = pd.read_csv(path).iloc[0]
                rows.append({"split_method": method, "split_seed": seed, "training_seed": 42,
                             "variant": variant, **{m: float(metric[m]) for m in METRICS}})

    DEST.mkdir(parents=True, exist_ok=True)
    per_split = pd.DataFrame(rows)
    per_split.to_csv(DEST / "per_split_metrics.csv", index=False)

    summary = per_split.groupby(["split_method", "variant"], sort=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(DEST / "mean_sd_by_method.csv", index=False)

    full = per_split[per_split.variant == "full"].drop(columns="variant")
    deltas = []
    for variant in VARIANTS[1:]:
        abl = per_split[per_split.variant == variant].drop(columns="variant")
        paired = full.merge(abl, on=["split_method", "split_seed", "training_seed"], suffixes=("_full", "_ablated"))
        for _, row in paired.iterrows():
            item = {"split_method": row.split_method, "split_seed": int(row.split_seed), "variant": variant}
            for metric in METRICS:
                item[f"delta_{metric}_ablated_minus_full"] = row[f"{metric}_ablated"] - row[f"{metric}_full"]
            deltas.append(item)
    delta_frame = pd.DataFrame(deltas)
    delta_frame.to_csv(DEST / "paired_branch_deltas.csv", index=False)
    delta_columns = [column for column in delta_frame.columns if column.startswith("delta_")]
    delta_frame.groupby(["split_method", "variant"], sort=False)[delta_columns].mean().reset_index().to_csv(
        DEST / "mean_branch_deltas_by_method.csv", index=False
    )
    print(summary.to_string())
    print(f"\nSaved results to {DEST}")


if __name__ == "__main__":
    main()

