#!/usr/bin/env python3
"""Compare scaffold and compound-grouped random evaluations across split seeds."""

import argparse
from pathlib import Path

import pandas as pd


METRICS = ("rmse", "mae", "r2", "spearman")
METHODS = ("scaffold", "group_random")


def metrics_path(root: Path, experiment: str, method: str, split_seed: int, training_seed: int) -> Path:
    if method == "scaffold" and split_seed == 42:
        return (
            root / "pharmacophore_improvement" / "outputs" / experiment /
            "scaffold_seed42" / f"train_seed{training_seed}" / "evaluation" / "metrics.csv"
        )
    return (
        root / "studies" / "data_split_sensitivity" / "outputs" / experiment /
        f"{method}_seed{split_seed}" / f"train_seed{training_seed}" / "evaluation" / "metrics.csv"
    )


def markdown(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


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
    for method in METHODS:
        for split_seed in args.split_seeds:
            path = metrics_path(root, args.experiment, method, split_seed, args.training_seed)
            if not path.exists():
                raise FileNotFoundError(f"Missing {method} evaluation for split seed {split_seed}: {path}")
            values = pd.read_csv(path).iloc[0]
            rows.append({
                "experiment": args.experiment,
                "split_method": method,
                "split_seed": split_seed,
                "training_seed": args.training_seed,
                **{metric: float(values[metric]) for metric in METRICS},
            })

    results = pd.DataFrame(rows).sort_values(["split_method", "split_seed"])
    results.to_csv(destination / f"{args.experiment}_method_per_split.csv", index=False)

    summaries = []
    for method, group in results.groupby("split_method", sort=False):
        summaries.append({
            "experiment": args.experiment,
            "split_method": method,
            "n_split_seeds": len(group),
            **{f"{metric}_mean": group[metric].mean() for metric in METRICS},
            **{f"{metric}_sd": group[metric].std(ddof=1) for metric in METRICS},
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(destination / f"{args.experiment}_method_summary.csv", index=False)

    scaffold = results[results.split_method == "scaffold"][["split_seed", *METRICS]]
    random = results[results.split_method == "group_random"][["split_seed", *METRICS]]
    paired = scaffold.merge(random, on="split_seed", suffixes=("_scaffold", "_group_random"), validate="one_to_one")
    for metric in METRICS:
        paired[f"group_random_minus_scaffold_{metric}"] = paired[f"{metric}_group_random"] - paired[f"{metric}_scaffold"]
    paired.to_csv(destination / f"{args.experiment}_group_random_vs_scaffold.csv", index=False)

    report = [
        f"# {args.experiment}: scaffold versus group-random splitting",
        "",
        "Training seed is fixed at 42. Negative group-random-minus-scaffold RMSE or MAE values mean the group-random test was easier for the model.",
        "",
        "## Per-split results",
        "",
        markdown(results),
        "",
        "## Summary by splitting method",
        "",
        markdown(summary),
        "",
        "## Matched method differences",
        "",
        markdown(paired),
    ]
    (destination / f"{args.experiment}_method_comparison.md").write_text("\n".join(report), encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nMatched group-random minus scaffold differences")
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()

