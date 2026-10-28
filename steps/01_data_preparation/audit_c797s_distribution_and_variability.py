"""Read-only summaries for the C797S reviewer-response analyses.

The script reports mutation-context representation across existing data splits
and the observed variability of repeated IC50 measurements. It never modifies
model inputs, data splits, checkpoints, or model outputs.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = ROOT / "data" / "processed" / "c797s_context.csv"
OUT = ROOT / "data" / "processed"

SPLIT_ROOTS = {
    ("group_random", 42): ROOT / "data" / "splits",
    ("scaffold", 42): ROOT / "data" / "splits",
    ("group_random", 123): ROOT / "data" / "splits",
    ("group_random", 2024): ROOT / "data" / "splits",
    ("scaffold", 123): ROOT / "data" / "splits",
    ("scaffold", 2024): ROOT / "data" / "splits",
}


def main() -> None:
    context = pd.read_csv(CONTEXT)
    labels = sorted(context["context_label"].unique())

    overall = (
        context.groupby("context_label", as_index=False)
        .agg(
            context_records=("compound_id", "size"),
            unique_compounds=("compound_id", "nunique"),
            total_measurements=("n_measurements", "sum"),
        )
        .sort_values("context_records", ascending=False)
    )
    overall["context_record_percent"] = 100 * overall["context_records"] / len(context)
    overall.to_csv(OUT / "c797s_context_distribution.csv", index=False)

    split_rows = []
    for (scheme, seed), root in SPLIT_ROOTS.items():
        for split in ("train", "val", "test"):
            file = root / f"c797s_{scheme}_seed{seed}_{split}.csv"
            frame = pd.read_csv(file)
            grouped = frame.groupby("context_label").agg(
                context_records=("compound_id", "size"),
                unique_compounds=("compound_id", "nunique"),
            )
            for label in labels:
                values = grouped.loc[label] if label in grouped.index else None
                count = 0 if values is None else int(values["context_records"])
                split_rows.append(
                    {
                        "split_scheme": scheme,
                        "seed": seed,
                        "partition": split,
                        "context_label": label,
                        "context_records": count,
                        "unique_compounds": 0 if values is None else int(values["unique_compounds"]),
                        "partition_record_percent": round(100 * count / len(frame), 2),
                    }
                )
    split_summary = pd.DataFrame(split_rows)
    split_summary.to_csv(OUT / "c797s_split_context_distribution.csv", index=False)

    repeated = context.loc[context["n_measurements"] > 1].copy()
    sd = repeated["pIC50_sd"].dropna()
    variability = pd.DataFrame(
        [
            {
                "aggregated_context_records": len(context),
                "unique_compounds": context["compound_id"].nunique(),
                "raw_ic50_measurements_before_aggregation": int(context["n_measurements"].sum()),
                "context_records_with_repeated_measurements": len(repeated),
                "percent_context_records_repeated": round(100 * len(repeated) / len(context), 2),
                "median_measurements_per_repeated_context": float(repeated["n_measurements"].median()),
                "max_measurements_per_context": int(context["n_measurements"].max()),
                "median_within_context_pIC50_sd": float(sd.median()),
                "mean_within_context_pIC50_sd": float(sd.mean()),
                "pIC50_sd_iqr": float(sd.quantile(0.75) - sd.quantile(0.25)),
                "maximum_within_context_pIC50_sd": float(sd.max()),
                "repeated_contexts_pIC50_sd_gt_0_5": int((sd > 0.5).sum()),
                "repeated_contexts_pIC50_sd_gt_1_0": int((sd > 1.0).sum()),
                "excluded_for_variability": 0,
            }
        ]
    )
    variability.to_csv(OUT / "c797s_replicate_variability_summary.csv", index=False)

    variability_by_context = (
        context.assign(repeated=context["n_measurements"] > 1)
        .groupby("context_label", as_index=False)
        .agg(
            aggregated_context_records=("compound_id", "size"),
            total_measurements=("n_measurements", "sum"),
            repeated_context_records=("repeated", "sum"),
            median_pIC50_sd=("pIC50_sd", "median"),
            max_pIC50_sd=("pIC50_sd", "max"),
        )
        .sort_values("aggregated_context_records", ascending=False)
    )
    variability_by_context.to_csv(OUT / "c797s_replicate_variability_by_context.csv", index=False)

    print("OVERALL C797S CONTEXT DISTRIBUTION")
    print(overall.to_string(index=False))
    print("\nREPLICATE VARIABILITY")
    print(variability.to_string(index=False))
    print("\nSEED-42 PARTITION REPRESENTATION")
    print(
        split_summary.loc[split_summary["seed"].eq(42)]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
