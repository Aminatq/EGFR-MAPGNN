#!/usr/bin/env python3
"""Compare one selected architecture across scaffold split seeds."""

import argparse
from pathlib import Path

import pandas as pd


METRICS = ("rmse", "mae", "r2", "spearman")


def metrics_path(root: Path, experiment: str, split_seed: int, training_seed: int) -> Path:
    if split_seed == 42:
        return (
            root / "pharmacophore_improvement" / "outputs" / experiment /
            "scaffold_seed42" / f"train_seed{training_seed}" / "evaluation" / "metrics.csv"
        )
    return (
        root / "studies" / "data_split_sensitivity" / "outputs" / experiment /
        f"scaffold_seed{split_seed}" / f"train_seed{training_seed}" / "evaluation" / "metrics.csv"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--experiment", required=True, choices=["improved_a", "improved_b", "improved_c"])
    parser.add_argument("--split_seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--training_seed", type=int, default=42)
    parser.add_argument("--output_dir", default="studies/data_split_sensitivity/outputs/comparison")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    destination = root / args.output_dir
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    for split_seed in args.split_seeds:
        path = metrics_path(root, args.experiment, split_seed, args.training_seed)
        if not path.exists():
            raise FileNotFoundError(f"Missing evaluation for scaffold seed {split_seed}: {path}")
        values = pd.read_csv(path).iloc[0]
        rows.append({
            "experiment": args.experiment,
            "scaffold_split_seed": split_seed,
            "training_seed": args.training_seed,
            **{metric: float(values[metric]) for metric in METRICS},
        })

    results = pd.DataFrame(rows).sort_values("scaffold_split_seed")
    results.to_csv(destination / f"{args.experiment}_split_comparison.csv", index=False)
    aggregate = pd.DataFrame([{
        "experiment": args.experiment,
        "n_splits": len(results),
        **{f"{metric}_mean": results[metric].mean() for metric in METRICS},
        **{f"{metric}_sd": results[metric].std(ddof=1) for metric in METRICS},
    }])
    aggregate.to_csv(destination / f"{args.experiment}_split_summary.csv", index=False)
    print(results.to_string(index=False))
    print("\nAcross-split summary")
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()

