"""Read-only audit of the rule-based EGFR mutation annotations.

This script does not alter source data, processed data, splits, checkpoints, or
model results. It reports whether C797S-containing multi-mutation contexts are
explicitly supported by tokens in the ChEMBL assay descriptions.
"""

from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "3_EGFR_categorized_complete.csv"
REPORT = ROOT / "data" / "processed" / "mutation_annotation_audit.csv"


def as_bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "t"}
    )


def contains(series: pd.Series, pattern: str) -> pd.Series:
    return series.fillna("").astype(str).str.upper().str.contains(
        pattern, regex=True, na=False
    )


def main() -> None:
    raw = pd.read_csv(RAW)
    text = raw["assay_description"].fillna("").astype(str).str.upper()

    # These are the same explicit token rules used in prepare_data.py.
    raw["mut_l858r"] = as_bool(raw["L858R_Single"]) | contains(
        text, r"(?<![A-Z0-9])L858R(?![A-Z0-9])|\bLEU\s*858\s*ARG\b|\bLEU858ARG\b"
    )
    raw["mut_t790m"] = as_bool(raw["T790M_Single"]) | contains(
        text, r"(?<![A-Z0-9])T790M(?![A-Z0-9])|\bTHR\s*790\s*MET\b|\bTHR790MET\b"
    )
    raw["mut_c797s"] = as_bool(raw["C797S_Single"]) | contains(
        text, r"(?<![A-Z0-9])C797S(?![A-Z0-9])"
    )

    raw["pchembl_value"] = pd.to_numeric(raw["pchembl_value"], errors="coerce")
    data = raw.loc[
        raw["standard_type"].astype(str).str.upper().eq("IC50")
        & raw["pchembl_value"].notna()
        & raw["canonical_smiles"].notna()
    ].copy()
    c797s = data.loc[data["mut_c797s"]].copy()

    def row(name: str, mask: pd.Series) -> dict:
        subset = c797s.loc[mask]
        return {
            "category": name,
            "ic50_records": len(subset),
            "unique_compounds": subset["canonical_smiles"].nunique(),
            "unique_assay_descriptions": subset["assay_description"].nunique(),
        }

    triple = c797s["mut_l858r"] & c797s["mut_t790m"] & c797s["mut_c797s"]
    double_t790m = (~c797s["mut_l858r"]) & c797s["mut_t790m"] & c797s["mut_c797s"]
    c797s_only = (~c797s["mut_l858r"]) & (~c797s["mut_t790m"]) & c797s["mut_c797s"]

    audit = pd.DataFrame(
        [
            row("all_C797S_containing", pd.Series(True, index=c797s.index)),
            row("C797S_only", c797s_only),
            row("T790M_C797S", double_t790m),
            row("L858R_T790M_C797S", triple),
        ]
    )

    # Verify that all records called triple-mutant contain each mutation token.
    triple_descriptions = c797s.loc[triple, "assay_description"].fillna("").astype(str).str.upper()
    audit.loc[audit["category"] == "L858R_T790M_C797S", "triple_rows_with_all_three_explicit_tokens"] = (
        triple_descriptions.str.contains(r"(?<![A-Z0-9])L858R(?![A-Z0-9])", regex=True).to_numpy()
        & triple_descriptions.str.contains(r"(?<![A-Z0-9])T790M(?![A-Z0-9])", regex=True).to_numpy()
        & triple_descriptions.str.contains(r"(?<![A-Z0-9])C797S(?![A-Z0-9])", regex=True).to_numpy()
    ).sum()

    audit.to_csv(REPORT, index=False)
    print(audit.to_string(index=False))
    print(f"\nSaved read-only audit report: {REPORT}")


if __name__ == "__main__":
    main()
