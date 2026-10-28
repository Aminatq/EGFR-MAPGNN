#!/usr/bin/env python3
"""Build and optionally cache PyTorch Geometric samples for one dataset."""

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature import build_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context_csv", required=True)
    parser.add_argument("--sdf_dir", required=True)
    parser.add_argument("--output", required=True, help="Output .pt feature cache.")
    parser.add_argument("--metadata_output", required=True)
    parser.add_argument("--skipped_output", required=True)
    parser.add_argument("--max_rows", type=int, default=None)
    args = parser.parse_args()

    data, metadata, skipped = build_dataset(
        args.context_csv,
        args.sdf_dir,
        max_rows=args.max_rows,
        show_progress=True,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metadata_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.skipped_output).parent.mkdir(parents=True, exist_ok=True)

    torch.save(data, args.output)
    metadata.to_csv(args.metadata_output, index=False)
    skipped.to_csv(args.skipped_output, index=False)

    print(f"Saved {len(data):,} samples to {args.output}")
    print(f"Skipped {len(skipped):,} rows")


if __name__ == "__main__":
    main()
