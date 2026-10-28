"""Summarize full-model initialization variability on the fixed group-random seed-42 split."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_NAMES = ("rmse", "mae", "r2", "spearman")


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without requiring the optional tabulate package."""
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def compute_metrics(frame: pd.DataFrame) -> dict[str, float]:
    observed = frame["true_pIC50"].to_numpy(dtype=float)
    predicted = frame["pred_pIC50"].to_numpy(dtype=float)
    residual = observed - predicted
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    r2 = float(1.0 - np.sum(residual**2) / np.sum((observed - observed.mean()) ** 2))
    spearman = float(pd.Series(observed).rank().corr(pd.Series(predicted).rank(), method="pearson"))
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": spearman}


def load_predictions(path: Path, seed: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"compound_id", "context_label", "true_pIC50", "pred_pIC50"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame = frame[["compound_id", "context_label", "true_pIC50", "pred_pIC50"]].copy()
    if frame.duplicated(["compound_id", "context_label"]).any():
        raise ValueError(f"{path} contains duplicate compound-context rows.")
    return frame.rename(columns={"pred_pIC50": f"prediction_seed{seed}"})


def bootstrap_interval(frame: pd.DataFrame, repetitions: int, random_seed: int) -> pd.DataFrame:
    generator = np.random.default_rng(random_seed)
    compound_ids = frame["compound_id"].unique()
    clusters = {compound_id: group for compound_id, group in frame.groupby("compound_id", sort=False)}
    samples = []
    for _ in range(repetitions):
        chosen = generator.choice(compound_ids, size=len(compound_ids), replace=True)
        resampled = pd.concat([clusters[compound_id] for compound_id in chosen], ignore_index=True)
        samples.append(compute_metrics(resampled))
    values = pd.DataFrame(samples)
    return pd.DataFrame(
        {
            "metric": METRIC_NAMES,
            "lower_95": [values[name].quantile(0.025) for name in METRIC_NAMES],
            "upper_95": [values[name].quantile(0.975) for name in METRIC_NAMES],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed42_predictions", type=Path, required=True)
    parser.add_argument("--seed123_predictions", type=Path, required=True)
    parser.add_argument("--seed2024_predictions", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--bootstrap_repetitions", type=int, default=3000)
    parser.add_argument("--bootstrap_seed", type=int, default=20261027)
    args = parser.parse_args()

    prediction_paths = {42: args.seed42_predictions, 123: args.seed123_predictions, 2024: args.seed2024_predictions}
    per_seed_rows = []
    frames = []
    for seed, path in prediction_paths.items():
        frame = load_predictions(path, seed)
        per_seed_rows.append({"training_seed": seed, **compute_metrics(frame.rename(columns={f"prediction_seed{seed}": "pred_pIC50"}))})
        frames.append(frame)

    merged = frames[0]
    for seed, frame in zip(list(prediction_paths)[1:], frames[1:]):
        candidate = frame.rename(columns={"true_pIC50": f"true_pIC50_seed{seed}"})
        merged = merged.merge(candidate, on=["compound_id", "context_label"], how="inner", validate="one_to_one")
        if not np.allclose(merged["true_pIC50"], merged[f"true_pIC50_seed{seed}"], rtol=0.0, atol=1e-5):
            raise ValueError("Prediction files disagree on an experimental pIC50 value.")
        merged = merged.drop(columns=[f"true_pIC50_seed{seed}"])
    if len(merged) != len(frames[0]):
        raise ValueError("Prediction files do not contain the same fixed test records.")

    merged["pred_pIC50"] = merged[[f"prediction_seed{seed}" for seed in prediction_paths]].mean(axis=1)
    ensemble_metrics = compute_metrics(merged)
    intervals = bootstrap_interval(merged, args.bootstrap_repetitions, args.bootstrap_seed)
    per_seed = pd.DataFrame(per_seed_rows)
    summary = pd.DataFrame(
        {
            "metric": METRIC_NAMES,
            "mean": [per_seed[name].mean() for name in METRIC_NAMES],
            "sample_sd": [per_seed[name].std(ddof=1) for name in METRIC_NAMES],
            "three_seed_ensemble": [ensemble_metrics[name] for name in METRIC_NAMES],
        }
    ).merge(intervals, on="metric")

    args.outdir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.outdir / "per_training_seed_metrics.csv", index=False)
    summary.to_csv(args.outdir / "summary_and_bootstrap_ci.csv", index=False)
    merged.to_csv(args.outdir / "three_seed_ensemble_predictions.csv", index=False)

    lines = [
        "# Group-random seed-42 initialization-seed analysis", "",
        "All models used the same group-random seed-42 C797S test partition. Training seeds 42, 123, and 2024 quantify initialization and optimization variability.", "",
        "## Per-training-seed test metrics", "", markdown_table(per_seed), "",
        "## Mean, standard deviation, and compound-clustered bootstrap confidence intervals", "", markdown_table(summary), "",
        "Bootstrap intervals use the three-seed prediction ensemble and resample unique compounds while retaining their associated mutation-context records.",
    ]
    (args.outdir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
