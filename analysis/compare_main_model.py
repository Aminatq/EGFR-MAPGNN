#!/usr/bin/env python3
"""Compare the original full EGFR-MAPGNN across split methods and split seeds."""

import argparse
from pathlib import Path

import pandas as pd


METRICS = ("rmse", "mae", "r2", "spearman")
METHODS = ("scaffold", "group_random")


def metrics_path(root: Path, method: str, split_seed: int, training_seed: int) -> Path:
    if method == "scaffold" and split_seed == 42:
        return root / "ablation_study" / "outputs" / "full" / "scaffold_seed42" / "evaluation" / "metrics.csv"
    if method == "group_random" and split_seed == 42:
        return (
            root / "pharmacophore_improvement" / "outputs" / "controls" / "full" /
            "group_random_seed42" / f"train_seed{training_seed}" / "evaluation" / "metrics.csv"
        )
    return (
        root / "studies" / "data_split_sensitivity" / "outputs" / "main_full" /
        f"{method}_seed{split_seed}" / f"train_seed{training_seed}" / "evaluation" / "metrics.csv"
    )


def markdown(frame):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--split_seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--training_seed", type=int, default=42)
    parser.add_argument("--output_dir", default="studies/data_split_sensitivity/outputs/main_full_comparison")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    destination = root / args.output_dir
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    for method in METHODS:
        for split_seed in args.split_seeds:
            path = metrics_path(root, method, split_seed, args.training_seed)
            if not path.exists():
                raise FileNotFoundError(f"Missing main-model result for {method} seed {split_seed}: {path}")
            values = pd.read_csv(path).iloc[0]
            rows.append({
                "model": "main_full",
                "split_method": method,
                "split_seed": split_seed,
                "training_seed": args.training_seed,
                **{metric: float(values[metric]) for metric in METRICS},
            })
    results = pd.DataFrame(rows).sort_values(["split_method", "split_seed"])
    results.to_csv(destination / "main_full_per_split.csv", index=False)

    summaries = []
    for method, group in results.groupby("split_method", sort=False):
        summaries.append({
            "model": "main_full", "split_method": method, "n_split_seeds": len(group),
            **{f"{m}_mean": group[m].mean() for m in METRICS},
            **{f"{m}_sd": group[m].std(ddof=1) for m in METRICS},
        })
    summary = pd.DataFrame(summaries)
    summary.to_csv(destination / "main_full_method_summary.csv", index=False)

    scaffold = results[results.split_method == "scaffold"][["split_seed", *METRICS]]
    random = results[results.split_method == "group_random"][["split_seed", *METRICS]]
    paired = scaffold.merge(random, on="split_seed", suffixes=("_scaffold", "_group_random"), validate="one_to_one")
    for metric in METRICS:
        paired[f"group_random_minus_scaffold_{metric}"] = paired[f"{metric}_group_random"] - paired[f"{metric}_scaffold"]
    paired.to_csv(destination / "main_full_group_random_vs_scaffold.csv", index=False)

    report = [
        "# Original full EGFR-MAPGNN split-sensitivity analysis", "",
        "The architecture and training seed are fixed. Only the split method and split seed change.", "",
        "## Per-split results", "", markdown(results), "",
        "## Summary by method", "", markdown(summary), "",
        "## Group-random minus scaffold", "", markdown(paired),
    ]
    (destination / "main_full_split_report.md").write_text("\n".join(report), encoding="utf-8")
    print(results.to_string(index=False))
    print("\nSummary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

