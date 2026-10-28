#!/usr/bin/env python3
"""Compare controls with improved pharmacophore experiments across matched seeds."""

import argparse
from pathlib import Path

import pandas as pd


CONTROLS = ("full", "no_pharmacophore")
IMPROVED = ("improved_a", "improved_b", "improved_c")
METRICS = ("rmse", "mae", "r2", "spearman")


def control_metrics(root: Path, name: str, seed: int) -> Path:
    base = root / "ablation_study" / "outputs" / name / "scaffold_seed42"
    return (base / "evaluation" if seed == 42 else base / f"train_seed{seed}" / "evaluation") / "metrics.csv"


def improved_metrics(root: Path, name: str, seed: int) -> Path:
    return root / "pharmacophore_improvement" / "outputs" / name / "scaffold_seed42" / f"train_seed{seed}" / "evaluation" / "metrics.csv"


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
    parser.add_argument("--output_dir", default="pharmacophore_improvement/outputs/comparison")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    destination = root / args.output_dir
    destination.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        for name in CONTROLS + IMPROVED:
            path = control_metrics(root, name, seed) if name in CONTROLS else improved_metrics(root, name, seed)
            if not path.exists():
                raise FileNotFoundError(f"Missing metrics for {name}, seed {seed}: {path}")
            values = pd.read_csv(path).iloc[0]
            rows.append({"training_seed": seed, "experiment": name, **{m: float(values[m]) for m in METRICS}})

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(destination / "per_seed_metrics.csv", index=False)

    summary_rows = []
    for name, group in per_seed.groupby("experiment", sort=False):
        row = {"experiment": name, "n_seeds": len(group)}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("rmse_mean").reset_index(drop=True)
    summary.to_csv(destination / "mean_sd_summary.csv", index=False)

    full = per_seed[per_seed.experiment == "full"][["training_seed", *METRICS]]
    delta_rows = []
    for name in tuple(x for x in CONTROLS + IMPROVED if x != "full"):
        other = per_seed[per_seed.experiment == name][["training_seed", *METRICS]]
        paired = full.merge(other, on="training_seed", suffixes=("_full", "_candidate"), validate="one_to_one")
        for _, row in paired.iterrows():
            delta_rows.append({
                "training_seed": int(row.training_seed),
                "experiment": name,
                **{f"delta_{m}_vs_full": row[f"{m}_candidate"] - row[f"{m}_full"] for m in METRICS},
            })
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(destination / "paired_deltas_vs_full.csv", index=False)

    report = [
        "# Pharmacophore improvement comparison",
        "",
        f"All candidates are compared on the fixed seed-42 scaffold partition using training seed(s): {', '.join(map(str, args.seeds))}. Lower RMSE and MAE and higher R2 and Spearman values are better.",
        "Standard deviations are undefined when only one training seed is included.",
        "",
        "## Mean and standard deviation",
        "",
        markdown(summary),
        "",
        "## Paired changes from the existing full model",
        "",
        "Positive RMSE or MAE deltas indicate worse performance than the existing full model.",
        "",
        markdown(deltas),
    ]
    (destination / "comparison_report.md").write_text("\n".join(report), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved comparison to {destination}")


if __name__ == "__main__":
    main()
