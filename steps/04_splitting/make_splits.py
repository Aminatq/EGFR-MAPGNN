#!/usr/bin/env python3
"""Create compound-group-aware random and scaffold splits for EGFR v2 datasets.

Outputs row-level CSV files for train/val/test plus compound-level split maps.
The same compound_id is never allowed to appear in more than one split.
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


SPLIT_ORDER = ["train", "val", "test"]


def ensure_required_columns(df: pd.DataFrame, path: str) -> None:
    required = {"compound_id", "smiles", "pIC50"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")


def get_scaffold(smiles: str, compound_id: str) -> str:
    """Return Bemis-Murcko scaffold SMILES; use molecule SMILES fallback for acyclic molecules."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return f"INVALID_{compound_id}"

    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol,
            includeChirality=False,
        )
    except Exception:
        scaffold = ""

    # Murcko scaffold can be empty for acyclic compounds. Use canonical SMILES fallback
    # so acyclic molecules are still grouped deterministically.
    if not scaffold:
        try:
            scaffold = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        except Exception:
            scaffold = f"EMPTY_{compound_id}"

    return scaffold


def compound_table(df: pd.DataFrame) -> pd.DataFrame:
    compounds = (
        df[["compound_id", "smiles"]]
        .drop_duplicates(subset=["compound_id"])
        .copy()
    )
    compounds["compound_id"] = compounds["compound_id"].astype(str)
    compounds["scaffold"] = [
        get_scaffold(smi, cid)
        for smi, cid in zip(compounds["smiles"], compounds["compound_id"])
    ]
    return compounds.reset_index(drop=True)


def normalize_fracs(train_frac: float, val_frac: float, test_frac: float):
    values = np.array([train_frac, val_frac, test_frac], dtype=float)
    if np.any(values < 0):
        raise ValueError("Split fractions cannot be negative.")
    total = values.sum()
    if total <= 0:
        raise ValueError("At least one split fraction must be positive.")
    values = values / total
    return dict(zip(SPLIT_ORDER, values.tolist()))


def group_random_split(compounds: pd.DataFrame, fracs: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shuffled = compounds.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)

    n_train = int(round(fracs["train"] * n))
    n_val = int(round(fracs["val"] * n))

    # Adjust to keep all compounds assigned exactly once.
    n_train = min(max(n_train, 0), n)
    n_val = min(max(n_val, 0), n - n_train)
    n_test = n - n_train - n_val

    splits = np.array(["test"] * n, dtype=object)
    splits[:n_train] = "train"
    splits[n_train:n_train + n_val] = "val"

    # If test fraction is zero, this still works because n_test becomes 0.
    shuffled = shuffled.copy()
    shuffled["split"] = splits
    shuffled["split_method"] = "group_random"
    return shuffled


def scaffold_split(compounds: pd.DataFrame, fracs: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    groups = []
    for scaffold, sub in compounds.groupby("scaffold"):
        groups.append({
            "scaffold": scaffold,
            "compound_ids": sub["compound_id"].astype(str).tolist(),
            "n": len(sub),
        })

    # Shuffle first to randomize equal-size scaffold groups, then sort largest first.
    rng.shuffle(groups)
    groups = sorted(groups, key=lambda x: x["n"], reverse=True)

    total = len(compounds)
    targets = {k: fracs[k] * total for k in SPLIT_ORDER}
    allowed = [k for k in SPLIT_ORDER if fracs[k] > 0]
    counts = {k: 0 for k in SPLIT_ORDER}
    assignment = {}

    for g in groups:
        best_split = None
        best_score = None
        for split in allowed:
            trial = counts.copy()
            trial[split] += g["n"]
            # Score total deviation from target compound counts.
            score = sum(abs(trial[s] - targets[s]) for s in allowed)
            # Mild tie-breaker toward currently smallest split fraction.
            current_fraction = counts[split] / max(targets[split], 1e-12)
            score += 1e-6 * current_fraction
            if best_score is None or score < best_score:
                best_score = score
                best_split = split
        assignment[g["scaffold"]] = best_split
        counts[best_split] += g["n"]

    out = compounds.copy()
    out["split"] = out["scaffold"].map(assignment)
    out["split_method"] = "scaffold"
    return out


def write_split_outputs(
    df: pd.DataFrame,
    split_map: pd.DataFrame,
    outdir: str,
    prefix: str,
    method: str,
    seed: int,
) -> dict:
    os.makedirs(outdir, exist_ok=True)

    split_map = split_map[["compound_id", "smiles", "scaffold", "split", "split_method"]].copy()

    map_path = os.path.join(outdir, f"{prefix}_{method}_seed{seed}_split_map.csv")
    split_map.to_csv(map_path, index=False)

    merged = df.copy()
    merged["compound_id"] = merged["compound_id"].astype(str)
    merged = merged.merge(
        split_map[["compound_id", "scaffold", "split"]],
        on="compound_id",
        how="left",
        validate="many_to_one",
    )

    if merged["split"].isna().any():
        raise RuntimeError(f"Some rows in {prefix}/{method} did not receive a split.")

    paths = {"map": map_path}
    for split in SPLIT_ORDER:
        sub = merged[merged["split"] == split].copy()
        if len(sub) == 0:
            continue
        p = os.path.join(outdir, f"{prefix}_{method}_seed{seed}_{split}.csv")
        sub.to_csv(p, index=False)
        paths[split] = p

    return paths


def summarize(prefix: str, method: str, split_map: pd.DataFrame, row_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in SPLIT_ORDER:
        cids = set(split_map.loc[split_map["split"] == split, "compound_id"].astype(str))
        sub_rows = row_df[row_df["compound_id"].astype(str).isin(cids)]
        rows.append({
            "dataset": prefix,
            "method": method,
            "split": split,
            "n_context_rows": len(sub_rows),
            "n_unique_compounds": len(cids),
            "n_scaffolds": split_map.loc[split_map["split"] == split, "scaffold"].nunique(),
        })
    return pd.DataFrame(rows)


def audit_no_overlap(split_map: pd.DataFrame, prefix: str, method: str) -> None:
    seen = {}
    for split in SPLIT_ORDER:
        cids = set(split_map.loc[split_map["split"] == split, "compound_id"].astype(str))
        for other, other_cids in seen.items():
            overlap = cids.intersection(other_cids)
            if overlap:
                raise RuntimeError(
                    f"Leakage in {prefix}/{method}: {split} and {other} share {len(overlap)} compounds."
                )
        seen[split] = cids


def process_dataset(path, prefix, outdir, seed, train_frac, val_frac, test_frac, make_scaffold=True):
    df = pd.read_csv(path)
    ensure_required_columns(df, path)
    df["compound_id"] = df["compound_id"].astype(str)

    fracs = normalize_fracs(train_frac, val_frac, test_frac)
    compounds = compound_table(df)

    print("\n" + "=" * 80)
    print(f"Dataset: {prefix}")
    print("=" * 80)
    print(f"Context rows     : {len(df):,}")
    print(f"Unique compounds : {len(compounds):,}")
    print(f"Unique scaffolds : {compounds['scaffold'].nunique():,}")
    print(f"Fractions        : train={fracs['train']:.2f}, val={fracs['val']:.2f}, test={fracs['test']:.2f}")

    summaries = []

    random_map = group_random_split(compounds, fracs, seed)
    audit_no_overlap(random_map, prefix, "group_random")
    write_split_outputs(df, random_map, outdir, prefix, "group_random", seed)
    summaries.append(summarize(prefix, "group_random", random_map, df))

    if make_scaffold:
        scaffold_map = scaffold_split(compounds, fracs, seed)
        audit_no_overlap(scaffold_map, prefix, "scaffold")
        write_split_outputs(df, scaffold_map, outdir, prefix, "scaffold", seed)
        summaries.append(summarize(prefix, "scaffold", scaffold_map, df))

    return pd.concat(summaries, axis=0, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--general_context", required=True)
    parser.add_argument("--c797s_context", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--general_train", type=float, default=0.85)
    parser.add_argument("--general_val", type=float, default=0.15)
    parser.add_argument("--general_test", type=float, default=0.0)
    parser.add_argument("--c797s_train", type=float, default=0.70)
    parser.add_argument("--c797s_val", type=float, default=0.15)
    parser.add_argument("--c797s_test", type=float, default=0.15)
    parser.add_argument("--no_general_scaffold", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    summary_parts = []
    summary_parts.append(
        process_dataset(
            args.general_context,
            "general_egfr",
            args.outdir,
            args.seed,
            args.general_train,
            args.general_val,
            args.general_test,
            make_scaffold=not args.no_general_scaffold,
        )
    )
    summary_parts.append(
        process_dataset(
            args.c797s_context,
            "c797s",
            args.outdir,
            args.seed,
            args.c797s_train,
            args.c797s_val,
            args.c797s_test,
            make_scaffold=True,
        )
    )

    summary = pd.concat(summary_parts, axis=0, ignore_index=True)
    summary_path = os.path.join(args.outdir, f"split_summary_seed{args.seed}.csv")
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("SPLIT SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))
    print(f"\nSaved summary: {summary_path}")
    print("\nSplit creation completed successfully.")


if __name__ == "__main__":
    main()
