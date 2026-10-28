#!/usr/bin/env python3
"""Summarize reviewer comparison test results across data-split seeds."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


METRICS = ["rmse", "mae", "r2", "spearman"]


def infer_metadata(path: Path) -> tuple[str, str, int]:
    text = str(path).lower()
    split_match = re.search(r"(group_random|scaffold)_seed(\d+)", text)
    if not split_match:
        raise ValueError(f"Cannot infer split method and seed from {path}")
    split_method, split_seed = split_match.group(1), int(split_match.group(2))
    filename = path.name.lower()
    if "_rf_" in filename:
        method = "ECFP4 + mutation random forest"
    elif "_lgbm_" in filename:
        method = "ECFP4 + mutation LightGBM"
    elif "_svr_" in filename:
        method = "ECFP4 + mutation SVR"
    elif "transfer_all_trainable" in filename:
        method = "Pretrained EGFR-MAPGNN (all layers trainable)"
    elif "direct_c797s" in filename:
        method = "Direct C797S EGFR-MAPGNN"
    else:
        raise ValueError(f"Cannot infer method from {path}")
    return method, split_method, split_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_root", default="studies/benchmarks/outputs")
    parser.add_argument("--split_seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--output_dir", default="studies/benchmarks/outputs/multiseed_summary")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.outputs_root).rglob("*_final_metrics.csv")):
        method, split_method, split_seed = infer_metadata(path)
        if split_seed not in args.split_seeds:
            continue
        frame = pd.read_csv(path)
        test = frame.loc[frame["split"].astype(str).str.lower().eq("test")]
        if len(test) != 1:
            raise ValueError(f"Expected exactly one test row in {path}")
        row = test.iloc[0].to_dict()
        rows.append({
            "method": method,
            "split_method": split_method,
            "split_seed": split_seed,
            "metrics_file": str(path),
            **{metric: float(row[metric]) for metric in METRICS},
        })
    if not rows:
        raise RuntimeError("No matching reviewer-comparison metrics were found.")

    detail = pd.DataFrame(rows).sort_values(["split_method", "method", "split_seed"])
    duplicate = detail.duplicated(["method", "split_method", "split_seed"], keep=False)
    if duplicate.any():
        duplicated_rows = detail.loc[duplicate, ["method", "split_method", "split_seed", "metrics_file"]]
        raise RuntimeError(f"Duplicate method/split/seed results found:\n{duplicated_rows.to_string(index=False)}")

    requested_count = len(set(args.split_seeds))
    grouped = detail.groupby(["method", "split_method"], as_index=False)
    summary = grouped.agg(
        n_split_seeds=("split_seed", "nunique"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
        spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
    )
    summary["complete"] = summary["n_split_seeds"].eq(requested_count)
    summary = summary.sort_values(["split_method", "rmse_mean"]).reset_index(drop=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output_dir / "per_seed_test_metrics.csv", index=False)
    summary.to_csv(output_dir / "mean_sd_test_metrics.csv", index=False)
    print("Per-seed test metrics:")
    print(detail.to_string(index=False))
    print("\nMean ± SD summary:")
    print(summary.to_string(index=False))
    if not summary["complete"].all():
        print("\nWARNING: At least one method is missing one or more requested split seeds.")


if __name__ == "__main__":
    main()


