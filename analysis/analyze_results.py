from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
OLD = PROJECT.parent / "egfr_mutation_v2"
OUT = PROJECT / "outputs" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)


RUNS = {
    "scaffold": {
        "label": "Scaffold",
        "new_metrics": PROJECT / "outputs/evaluation/scaffold_seed42/metrics.csv",
        "new_pred": PROJECT / "outputs/evaluation/scaffold_seed42/predictions.csv",
        "old_pred": OLD / "outputs/xgb_scaffold_seed42/xgb_c797s_scaffold_seed42_test_predictions.csv",
        "log": PROJECT / "outputs/stage2/scaffold_seed42/stage2_c797s_scaffold_seed42_training_log.csv",
    },
    "group_random": {
        "label": "Group-random",
        "new_metrics": PROJECT / "outputs/evaluation/group_random_seed42/metrics.csv",
        "new_pred": PROJECT / "outputs/evaluation/group_random_seed42/predictions.csv",
        "old_pred": OLD / "outputs/xgb_group_random_seed42/xgb_c797s_group_random_seed42_test_predictions.csv",
        "log": PROJECT / "outputs/stage2/group_random_seed42/stage2_c797s_group_random_seed42_training_log.csv",
    },
}


def metric_values(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = p - y
    ss_res = np.sum(e**2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "r2": float(1 - ss_res / ss_tot),
        "bias": float(np.mean(e)),
        "median_ae": float(np.median(np.abs(e))),
        "within_0.5": float(np.mean(np.abs(e) <= 0.5)),
        "within_1.0": float(np.mean(np.abs(e) <= 1.0)),
    }


def bootstrap_delta(
    y: np.ndarray, new: np.ndarray, old: np.ndarray, metric: str, n_boot: int = 10000
) -> tuple[float, float, float]:
    rng = np.random.default_rng(42)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if metric == "rmse":
            new_v = np.sqrt(np.mean((new[idx] - y[idx]) ** 2))
            old_v = np.sqrt(np.mean((old[idx] - y[idx]) ** 2))
        else:
            new_v = np.mean(np.abs(new[idx] - y[idx]))
            old_v = np.mean(np.abs(old[idx] - y[idx]))
        deltas[i] = new_v - old_v
    point = metric_values(y, new)[metric] - metric_values(y, old)[metric]
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return point, float(lo), float(hi)


summary_rows = []
comparison_rows = []
diagnostic_rows = []
context_rows = []
worst_rows = []
loaded = {}

for split, cfg in RUNS.items():
    new = pd.read_csv(cfg["new_pred"])
    old = pd.read_csv(cfg["old_pred"])
    match_cols = ["compound_id", "context_label", "split"]
    new["match_ordinal"] = new.groupby(match_cols, sort=False).cumcount()
    old["match_ordinal"] = old.groupby(match_cols, sort=False).cumcount()
    joined = new.merge(
        old[match_cols + ["match_ordinal", "true_pIC50", "neural_pred_pIC50", "xgb_pred_pIC50"]],
        on=match_cols + ["match_ordinal"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )
    if len(joined) != len(new) or len(joined) != len(old):
        raise RuntimeError(f"Prediction rows do not match for {split}")
    if not np.allclose(joined["true_pIC50_new"], joined["true_pIC50_old"], atol=1e-5):
        raise RuntimeError(f"Experimental targets do not match for {split}")

    y = joined["true_pIC50_new"].to_numpy(float)
    predictions = {
        "New neural (no XGBoost)": joined["pred_pIC50"].to_numpy(float),
        "Previous V2 neural": joined["neural_pred_pIC50"].to_numpy(float),
        "Previous V2 XGBoost": joined["xgb_pred_pIC50"].to_numpy(float),
    }
    loaded[split] = (joined, y, predictions)

    for model, pred in predictions.items():
        vals = metric_values(y, pred)
        summary_rows.append({"split_method": split, "model": model, "n": len(y), **vals})

    for baseline in ("Previous V2 neural", "Previous V2 XGBoost"):
        for metric in ("rmse", "mae"):
            point, lo, hi = bootstrap_delta(y, predictions["New neural (no XGBoost)"], predictions[baseline], metric)
            comparison_rows.append(
                {
                    "split_method": split,
                    "comparison": f"New neural minus {baseline}",
                    "metric": metric,
                    "delta": point,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
        new_err = np.abs(predictions["New neural (no XGBoost)"] - y)
        old_err = np.abs(predictions[baseline] - y)
        comparison_rows.append(
            {
                "split_method": split,
                "comparison": f"New neural minus {baseline}",
                "metric": "fraction_new_lower_absolute_error",
                "delta": float(np.mean(new_err < old_err)),
                "ci95_low": np.nan,
                "ci95_high": np.nan,
            }
        )

    log = pd.read_csv(cfg["log"])
    best = log.loc[log["val_rmse"].idxmin()]
    diagnostic_rows.append(
        {
            "split_method": split,
            "epochs_run": len(log),
            "best_epoch": int(best["epoch"]),
            "best_val_rmse": best["val_rmse"],
            "best_val_mae": best["val_mae"],
            "best_val_r2": best["val_r2"],
            "best_val_spearman": best["val_spearman"],
        }
    )

    new_pred = predictions["New neural (no XGBoost)"]
    joined["new_absolute_error"] = np.abs(new_pred - y)
    for context, group in joined.groupby("context_label"):
        idx = group.index.to_numpy()
        vals = metric_values(y[idx], new_pred[idx])
        context_rows.append({"split_method": split, "context_label": context, "n": len(idx), **vals})

    cols = ["compound_id", "context_label", "true_pIC50_new", "pred_pIC50", "new_absolute_error"]
    worst = joined.nlargest(10, "new_absolute_error")[cols].copy()
    worst.insert(0, "split_method", split)
    worst_rows.append(worst)

summary = pd.DataFrame(summary_rows)
comparisons = pd.DataFrame(comparison_rows)
diagnostics = pd.DataFrame(diagnostic_rows)
contexts = pd.DataFrame(context_rows)
worst = pd.concat(worst_rows, ignore_index=True)

summary.to_csv(OUT / "model_comparison.csv", index=False)
comparisons.to_csv(OUT / "paired_bootstrap_comparisons.csv", index=False)
diagnostics.to_csv(OUT / "training_diagnostics.csv", index=False)
contexts.to_csv(OUT / "performance_by_context.csv", index=False)
worst.to_csv(OUT / "largest_test_errors.csv", index=False)

integrity_rows = []
for split in ("scaffold", "group_random"):
    parts = {
        part: pd.read_csv(PROJECT / f"data/splits/c797s_{split}_seed42_{part}.csv")
        for part in ("train", "val", "test")
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        row = {"split_method": split, "pair": f"{left}-{right}"}
        for column in ("compound_id", "smiles", "scaffold"):
            row[f"shared_{column}"] = len(set(parts[left][column].dropna()) & set(parts[right][column].dropna()))
        integrity_rows.append(row)
integrity = pd.DataFrame(integrity_rows)
integrity.to_csv(OUT / "split_integrity.csv", index=False)


def markdown_table(frame: pd.DataFrame) -> str:
    def display(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|")

    headers = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(display(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


report = [
    "# EGFR-MAPGNN results analysis",
    "",
    "All comparisons use the same seed-42 test molecules within each split.",
    "Negative RMSE or MAE deltas favor the new no-XGBoost neural model.",
    "",
    "## Test-set performance",
    "",
    markdown_table(summary),
    "",
    "## Paired bootstrap comparisons",
    "",
    markdown_table(comparisons),
    "",
    "The intervals are percentile 95% confidence intervals from 10,000 paired bootstrap resamples.",
    "",
    "## Training diagnostics",
    "",
    markdown_table(diagnostics),
    "",
    "## Performance by mutation context",
    "",
    markdown_table(contexts),
    "",
    "## Largest test errors",
    "",
    markdown_table(worst),
    "",
    "## Split integrity",
    "",
    markdown_table(integrity),
]
(OUT / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")


print(f"Analysis written to {OUT}")
print(summary.to_string(index=False))
print("\nPaired comparisons")
print(comparisons.to_string(index=False))
print("\nTraining diagnostics")
print(diagnostics.to_string(index=False))
