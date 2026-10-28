#!/usr/bin/env python3
import argparse
import os
import re
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

MUT_COLS = [
    "mut_baseline",
    "mut_l858r",
    "mut_t790m",
    "mut_c797s",
    "mut_exon19del",
    "mut_other",
]


def canonicalize_smiles(value) -> Optional[str]:
    if pd.isna(value):
        return None
    try:
        mol = Chem.MolFromSmiles(str(value).strip())
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def bool_value(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).upper()
    text = text.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text)


def has_pattern(text: str, patterns) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def mutation_flags(row) -> pd.Series:
    text = normalize_text(row["assay_description"])

    l858r = bool_value(row.get("L858R_Single", False)) or has_pattern(
        text,
        [
            r"(?<![A-Z0-9])L858R(?![A-Z0-9])",
            r"\bLEU\s*858\s*ARG\b",
            r"\bLEU858ARG\b",
        ],
    )

    t790m = bool_value(row.get("T790M_Single", False)) or has_pattern(
        text,
        [
            r"(?<![A-Z0-9])T790M(?![A-Z0-9])",
            r"\bTHR\s*790\s*MET\b",
            r"\bTHR790MET\b",
        ],
    )

    c797s = bool_value(row.get("C797S_Single", False)) or has_pattern(
        text,
        [r"(?<![A-Z0-9])C797S(?![A-Z0-9])"],
    )

    exon19del = bool_value(row.get("Exon19_Deletion", False)) or has_pattern(
        text,
        [
            r"\bEXON\s*19\s*(?:DEL|DELETION)\b",
            r"\bEX19\s*DEL\b",
            r"\bEX19DEL\b",
            r"\bDEL\s*19\b",
            r"\bDEL19\b",
            r"\bE746\s*[-_/]?\s*A750\s*(?:DEL|DELETION)\b",
            r"\bE746[_-]?A750DEL\b",
            r"\bD746\s*[-_]\s*750\b",
        ],
    )

    known_tokens = {"L858R", "T790M", "C797S"}
    mutation_tokens = set(re.findall(r"\b[A-Z]\d+[A-Z]\b", text))
    explicit_other_token = bool(mutation_tokens - known_tokens)

    other = bool_value(row.get("Other_Mutations", False)) or explicit_other_token

    # If the assay explicitly says mutant but none of the known mutation classes
    # were detected, place it in the 'other' context instead of baseline.
    if ("MUTANT" in text or "MUTATION" in text) and not any(
        [l858r, t790m, c797s, exon19del, other]
    ):
        other = True

    baseline = not any([l858r, t790m, c797s, exon19del, other])

    return pd.Series(
        {
            "mut_baseline": int(baseline),
            "mut_l858r": int(l858r),
            "mut_t790m": int(t790m),
            "mut_c797s": int(c797s),
            "mut_exon19del": int(exon19del),
            "mut_other": int(other),
        }
    )


def context_label(row) -> str:
    labels = []
    if int(row["mut_l858r"]):
        labels.append("L858R")
    if int(row["mut_t790m"]):
        labels.append("T790M")
    if int(row["mut_c797s"]):
        labels.append("C797S")
    if int(row["mut_exon19del"]):
        labels.append("Exon19Del")
    if int(row["mut_other"]):
        labels.append("OtherMutation")
    return "/".join(labels) if labels else "Baseline_or_unspecified"


def build_compound_manifest(records: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    manifest = (
        records.groupby("smiles", as_index=False)
        .agg(molecule_chembl_id=("molecule_chembl_id", "first"))
        .copy()
    )

    if manifest["molecule_chembl_id"].isna().any():
        raise ValueError(
            f"{dataset_name}: missing molecule_chembl_id found. "
            "Use a deterministic fallback ID before SDF generation."
        )

    manifest["compound_id"] = manifest["molecule_chembl_id"].astype(str).str.strip()

    if manifest["compound_id"].duplicated().any():
        dup = manifest.loc[
            manifest["compound_id"].duplicated(keep=False), "compound_id"
        ].tolist()
        raise ValueError(f"Duplicate compound IDs detected: {dup[:10]}")

    manifest["sdf_file"] = manifest["compound_id"] + ".sdf"
    manifest["dataset"] = dataset_name

    return manifest[
        ["compound_id", "molecule_chembl_id", "smiles", "sdf_file", "dataset"]
    ].sort_values("compound_id").reset_index(drop=True)


def aggregate_ligand_context_pairs(records: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["smiles"] + MUT_COLS

    out = (
        records.groupby(group_cols, as_index=False, dropna=False)
        .agg(
            pIC50=("pchembl_value", "median"),
            pIC50_sd=("pchembl_value", "std"),
            n_measurements=("pchembl_value", "size"),
            n_assays=("assay_description", "nunique"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
        )
        .copy()
    )

    out["pIC50_sd"] = out["pIC50_sd"].fillna(0.0)
    out["context_label"] = out.apply(context_label, axis=1)

    id_map = dict(zip(manifest["smiles"], manifest["compound_id"]))
    sdf_map = dict(zip(manifest["smiles"], manifest["sdf_file"]))
    out["compound_id"] = out["smiles"].map(id_map)
    out["sdf_file"] = out["smiles"].map(sdf_map)

    first = [
        "compound_id",
        "molecule_chembl_id",
        "smiles",
        "sdf_file",
        "pIC50",
        "pIC50_sd",
        "n_measurements",
        "n_assays",
        "context_label",
    ] + MUT_COLS

    return out[first].sort_values(
        ["compound_id", "context_label"]
    ).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    raw = pd.read_csv(args.input)
    print(f"Raw records: {len(raw):,}")

    required = {
        "assay_description",
        "canonical_smiles",
        "molecule_chembl_id",
        "pchembl_value",
        "standard_type",
        "C797S_Single",
        "L858R_Single",
        "T790M_Single",
        "Exon19_Deletion",
        "Other_Mutations",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    raw["smiles"] = raw["canonical_smiles"].apply(canonicalize_smiles)
    invalid_smiles = int(raw["smiles"].isna().sum())
    print(f"Invalid/missing SMILES: {invalid_smiles:,}")

    flags = raw.apply(mutation_flags, axis=1)
    raw = pd.concat([raw, flags], axis=1)

    # Identify every ligand ever associated with a C797S-containing assay
    # BEFORE endpoint filtering. This is used for strict ligand-level exclusion.
    all_c797s_smiles = set(
        raw.loc[(raw["mut_c797s"] == 1) & raw["smiles"].notna(), "smiles"]
    )
    print(f"Unique ligands ever associated with C797S: {len(all_c797s_smiles):,}")

    data = raw.loc[
        raw["standard_type"].astype(str).str.upper().eq("IC50")
    ].copy()
    data["pchembl_value"] = pd.to_numeric(data["pchembl_value"], errors="coerce")
    data = data.dropna(subset=["smiles", "pchembl_value", "molecule_chembl_id"])
    data = data[np.isfinite(data["pchembl_value"])].copy()
    print(f"Usable IC50 records with pChEMBL values: {len(data):,}")

    c797s_records = data.loc[data["mut_c797s"] == 1].copy()

    general_candidates = data.loc[data["mut_c797s"] == 0].copy()
    overlap_mask = general_candidates["smiles"].isin(all_c797s_smiles)
    excluded_overlap = general_candidates.loc[overlap_mask].copy()
    general_records = general_candidates.loc[~overlap_mask].copy()

    general_manifest = build_compound_manifest(general_records, "general_egfr")
    c797s_manifest = build_compound_manifest(c797s_records, "c797s")

    general_context = aggregate_ligand_context_pairs(general_records, general_manifest)
    c797s_context = aggregate_ligand_context_pairs(c797s_records, c797s_manifest)

    general_smiles = set(general_manifest["smiles"])
    c797s_smiles = set(c797s_manifest["smiles"])
    shared = general_smiles & c797s_smiles
    if shared:
        raise RuntimeError(f"Leakage detected: {len(shared)} shared canonical SMILES")

    paths = {
        "general_context": os.path.join(args.outdir, "general_egfr_context.csv"),
        "c797s_context": os.path.join(args.outdir, "c797s_context.csv"),
        "general_manifest": os.path.join(args.outdir, "general_compound_manifest.csv"),
        "c797s_manifest": os.path.join(args.outdir, "c797s_compound_manifest.csv"),
        "excluded_overlap": os.path.join(args.outdir, "excluded_c797s_overlap_records.csv"),
    }

    general_context.to_csv(paths["general_context"], index=False)
    c797s_context.to_csv(paths["c797s_context"], index=False)
    general_manifest.to_csv(paths["general_manifest"], index=False)
    c797s_manifest.to_csv(paths["c797s_manifest"], index=False)
    excluded_overlap.to_csv(paths["excluded_overlap"], index=False)

    summary = pd.DataFrame(
        [
            {
                "dataset": "general_egfr",
                "activity_records_before_aggregation": len(general_records),
                "ligand_context_pairs": len(general_context),
                "unique_molecules": len(general_manifest),
            },
            {
                "dataset": "c797s",
                "activity_records_before_aggregation": len(c797s_records),
                "ligand_context_pairs": len(c797s_context),
                "unique_molecules": len(c797s_manifest),
            },
        ]
    )
    summary["shared_smiles_between_stages"] = len(shared)
    summary.to_csv(os.path.join(args.outdir, "cleaning_summary.csv"), index=False)

    print("\n" + "=" * 78)
    print("FINAL DATA SUMMARY")
    print("=" * 78)
    print(summary.to_string(index=False))
    print(f"Excluded non-C797S records due to C797S ligand overlap: {len(excluded_overlap):,}")

    print("\nC797S mutation-context distribution:")
    print(c797s_context["context_label"].value_counts().to_string())

    print("\n6D mutation vector order:")
    print("[baseline_or_unspecified, L858R, T790M, C797S, Exon19Del, OtherMutation]")

    print("\nSaved files:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print(f"  summary: {os.path.join(args.outdir, 'cleaning_summary.csv')}")


if __name__ == "__main__":
    main()
