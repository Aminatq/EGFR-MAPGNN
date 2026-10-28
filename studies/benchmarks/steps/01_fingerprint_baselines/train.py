#!/usr/bin/env python3
"""Train validation-selected mutation-aware ECFP4 regression baselines.

The script uses the same CSV partitions as EGFR-MAPGNN. Each input is a
2,048-bit radius-2 Morgan fingerprint concatenated with the six mutation
indicators. Model selection uses validation RMSE only; the test set is scored
once after selection.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from scipy.stats import spearmanr

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
except ImportError as exc:
    raise SystemExit(
        "scikit-learn is required for the reviewer fingerprint baselines. "
        "Install the version listed in requirements.txt "
        "in the cluster environment before running this script."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MUTATION_COLUMNS = [
    "mut_baseline",
    "mut_l858r",
    "mut_t790m",
    "mut_c797s",
    "mut_exon19del",
    "mut_other",
]
METRIC_COLUMNS = ["split", "rmse", "mae", "r2", "spearman", "n_samples"]


def parse_values(values: str, cast):
    return [cast(value.strip()) for value in values.split(",") if value.strip()]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    residual = y_true - y_pred
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    rho = spearmanr(y_true, y_pred).statistic
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
        "spearman": float(rho) if rho is not None else float("nan"),
    }


def fingerprint(smiles: str, n_bits: int, radius: int) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    bit_vector = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    out = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, out)
    return out


def load_split(
    path: Path,
    n_bits: int,
    radius: int,
    include_mutation: bool,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path).reset_index(drop=True)
    required = {"smiles", "pIC50"}
    if include_mutation:
        required.update(MUTATION_COLUMNS)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    bits = np.vstack([fingerprint(smiles, n_bits, radius) for smiles in frame["smiles"]])
    if include_mutation:
        mutation = frame[MUTATION_COLUMNS].to_numpy(dtype=np.float32)
        x = np.concatenate([bits, mutation], axis=1)
    else:
        x = bits
    y = frame["pIC50"].to_numpy(dtype=np.float64)
    return frame, x, y


def model_candidates(args: argparse.Namespace) -> Iterable[Tuple[str, Dict[str, Any], Any]]:
    if args.model == "rf":
        for max_features in args.rf_max_features.split(","):
            parsed_max_features: Any
            max_features = max_features.strip()
            parsed_max_features = float(max_features) if "." in max_features else max_features
            for min_samples_leaf in parse_values(args.rf_min_samples_leaf, int):
                params = {
                    "n_estimators": args.rf_n_estimators,
                    "max_features": parsed_max_features,
                    "min_samples_leaf": min_samples_leaf,
                }
                model = RandomForestRegressor(
                    random_state=args.seed,
                    n_jobs=args.n_jobs,
                    **params,
                )
                yield "random_forest", params, model
    else:
        for c_value in parse_values(args.svr_c, float):
            for epsilon in parse_values(args.svr_epsilon, float):
                params = {"C": c_value, "epsilon": epsilon, "gamma": args.svr_gamma}
                model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("svr", SVR(kernel="rbf", **params)),
                ])
                yield "support_vector_regression", params, model


def save_predictions(path: Path, frame: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    result = frame.copy()
    result["true_pIC50"] = y_true
    result["pred_pIC50"] = y_pred
    result["absolute_error"] = np.abs(y_true - y_pred)
    result.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--model", required=True, choices=["rf", "svr"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_bits", type=int, default=2048)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--no_mutation", action="store_true")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--rf_n_estimators", type=int, default=500)
    parser.add_argument("--rf_max_features", default="sqrt,0.5")
    parser.add_argument("--rf_min_samples_leaf", default="1,2")
    parser.add_argument("--svr_c", default="1,10,100")
    parser.add_argument("--svr_epsilon", default="0.05,0.10,0.20")
    parser.add_argument("--svr_gamma", default="scale")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    train_frame, x_train, y_train = load_split(
        Path(args.train_csv), args.n_bits, args.radius, not args.no_mutation
    )
    val_frame, x_val, y_val = load_split(
        Path(args.val_csv), args.n_bits, args.radius, not args.no_mutation
    )
    test_frame, x_test, y_test = load_split(
        Path(args.test_csv), args.n_bits, args.radius, not args.no_mutation
    )

    candidate_rows = []
    best = None
    for model_label, params, model in model_candidates(args):
        model.fit(x_train, y_train)
        val_prediction = model.predict(x_val)
        val_scores = metrics(y_val, val_prediction)
        row = {"model": model_label, **params, **{f"val_{k}": v for k, v in val_scores.items()}}
        candidate_rows.append(row)
        if best is None or val_scores["rmse"] < best[0]:
            best = (val_scores["rmse"], model_label, params, model)

    if best is None:
        raise RuntimeError("No hyperparameter candidates were generated.")
    _, model_label, selected_params, selected_model = best

    train_pred = selected_model.predict(x_train)
    val_pred = selected_model.predict(x_val)
    test_pred = selected_model.predict(x_test)
    metric_rows = []
    for split, y_true, y_pred in [
        ("train", y_train, train_pred),
        ("val", y_val, val_pred),
        ("test", y_test, test_pred),
    ]:
        metric_rows.append({"split": split, **metrics(y_true, y_pred), "n_samples": len(y_true)})

    pd.DataFrame(candidate_rows).sort_values("val_rmse").to_csv(
        outdir / f"{args.run_name}_validation_grid.csv", index=False
    )
    pd.DataFrame(metric_rows, columns=METRIC_COLUMNS).to_csv(
        outdir / f"{args.run_name}_final_metrics.csv", index=False
    )
    save_predictions(outdir / f"{args.run_name}_final_train_predictions.csv", train_frame, y_train, train_pred)
    save_predictions(outdir / f"{args.run_name}_final_val_predictions.csv", val_frame, y_val, val_pred)
    save_predictions(outdir / f"{args.run_name}_final_test_predictions.csv", test_frame, y_test, test_pred)

    config = vars(args).copy()
    config.update({
        "timestamp": datetime.now().isoformat(),
        "representation": "2048-bit radius-2 Morgan fingerprint (ECFP4) + six mutation indicators"
        if not args.no_mutation else "2048-bit radius-2 Morgan fingerprint (ECFP4)",
        "feature_dimension": int(x_train.shape[1]),
        "selected_model": model_label,
        "selected_params": selected_params,
        "selection_metric": "validation RMSE",
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
    })
    with (outdir / f"{args.run_name}_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    print(f"Selected {model_label}: {selected_params}")
    print(pd.DataFrame(metric_rows).to_string(index=False))


if __name__ == "__main__":
    main()


