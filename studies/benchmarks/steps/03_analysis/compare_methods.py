#!/usr/bin/env python3
"""Combine completed reviewer-comparison metrics into a single test-set table."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


REQUIRED = ["split", "rmse", "mae", "r2", "spearman"]


def infer_split_and_method(path: Path) -> tuple[str, str]:
    text = str(path).lower()
    match = re.search(r"(group_random|scaffold)_seed(\d+)", text)
    split = f"{match.group(1)}_seed{match.group(2)}" if match else "unspecified"
    filename = path.name.lower()
    if "_rf_" in filename:
        method = "ECFP4 + mutation / random forest"
    elif "_lgbm_" in filename:
        method = "ECFP4 + mutation / LightGBM"
    elif "_svr_" in filename:
        method = "ECFP4 + mutation / support vector regression"
    elif "direct_c797s" in filename:
        method = "EGFR-MAPGNN / direct C797S training"
    elif "transfer_all_trainable" in filename:
        method = "EGFR-MAPGNN / Stage 1 pretraining, all layers trainable"
    else:
        method = path.stem.replace("_final_metrics", "")
    return split, method


def test_row(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    test = frame.loc[frame["split"].astype(str).str.lower().eq("test")].copy()
    if len(test) != 1:
        raise ValueError(f"{path} must contain exactly one test row.")
    return test


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("*_final_metrics.csv")):
        split, method = infer_split_and_method(path)
        test = test_row(path)
        test.insert(0, "method", method)
        test.insert(1, "split_strategy", split)
        test.insert(2, "metrics_file", str(path))
        rows.append(test)
    if not rows:
        raise RuntimeError(f"No *_final_metrics.csv files found below {root}")
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_root", default="studies/benchmarks/outputs")
    parser.add_argument("--output_csv", default="studies/benchmarks/outputs/reviewer_test_set_comparison.csv")
    parser.add_argument(
        "--reference_metrics",
        action="append",
        default=[],
        metavar="METHOD|SPLIT|PATH",
        help="Existing transfer-learning metric file to add. Quote the complete value in the shell.",
    )
    args = parser.parse_args()
    summary = collect(Path(args.outputs_root))
    reference_rows = []
    for value in args.reference_metrics:
        parts = value.split("|", maxsplit=2)
        if len(parts) != 3:
            raise ValueError("Each --reference_metrics value must be METHOD|SPLIT|PATH")
        method, split, metrics_path = (part.strip() for part in parts)
        test = test_row(Path(metrics_path))
        test.insert(0, "method", method)
        test.insert(1, "split_strategy", split)
        test.insert(2, "metrics_file", metrics_path)
        reference_rows.append(test)
    if reference_rows:
        summary = pd.concat([summary, *reference_rows], ignore_index=True)
    summary = summary.sort_values(["split_strategy", "rmse", "mae"], na_position="last").reset_index(drop=True)
    destination = Path(args.output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(destination, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()


