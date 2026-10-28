#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import os

from torch_geometric.loader import DataLoader

from src.feature import build_dataset, NODE_DIM, EDGE_DIM, PHARM_DIM, MUT_DIM


def inspect_dataset(name, context_csv, sdf_dir, n):
    print("\n" + "=" * 80)
    print(f"Testing {name}")
    print("=" * 80)

    data_list, kept, skipped = build_dataset(
        context_csv=context_csv,
        sdf_dir=sdf_dir,
        max_rows=n,
        show_progress=True,
    )

    print(f"Requested rows : {n}")
    print(f"Built samples  : {len(data_list)}")
    print(f"Skipped samples: {len(skipped)}")

    if len(skipped) > 0:
        print("\nSkipped preview:")
        print(skipped.head().to_string(index=False))

    if not data_list:
        raise RuntimeError(f"No data objects built for {name}")

    d = data_list[0]
    print("\nSingle molecule shapes:")
    print(f"x          : {tuple(d.x.shape)}   expected [n_atoms, {NODE_DIM}]")
    print(f"edge_index : {tuple(d.edge_index.shape)}")
    print(f"edge_attr  : {tuple(d.edge_attr.shape)} expected [n_edges, {EDGE_DIM}]")
    print(f"ph3d       : {tuple(d.ph3d.shape)}      expected [1, {PHARM_DIM}]")
    print(f"mut        : {tuple(d.mut.shape)}       expected [1, {MUT_DIM}]")
    print(f"y          : {tuple(d.y.shape)}")

    loader = DataLoader(data_list, batch_size=min(8, len(data_list)), shuffle=False)
    batch = next(iter(loader))

    print("\nBatch shapes:")
    print(f"x          : {tuple(batch.x.shape)}")
    print(f"edge_index : {tuple(batch.edge_index.shape)}")
    print(f"edge_attr  : {tuple(batch.edge_attr.shape)}")
    print(f"ph3d       : {tuple(batch.ph3d.shape)} expected [batch, {PHARM_DIM}]")
    print(f"mut        : {tuple(batch.mut.shape)}  expected [batch, {MUT_DIM}]")
    print(f"y          : {tuple(batch.y.shape)}")

    return len(data_list), len(skipped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--general_context", required=True)
    parser.add_argument("--c797s_context", required=True)
    parser.add_argument("--general_sdf_dir", required=True)
    parser.add_argument("--c797s_sdf_dir", required=True)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    print("Feature dimensions:")
    print(f"NODE_DIM  = {NODE_DIM}")
    print(f"EDGE_DIM  = {EDGE_DIM}")
    print(f"PHARM_DIM = {PHARM_DIM}")
    print(f"MUT_DIM   = {MUT_DIM}")

    inspect_dataset("general EGFR", args.general_context, args.general_sdf_dir, args.n)
    inspect_dataset("C797S", args.c797s_context, args.c797s_sdf_dir, args.n)

    print("\nFeature test completed successfully.")


if __name__ == "__main__":
    main()
