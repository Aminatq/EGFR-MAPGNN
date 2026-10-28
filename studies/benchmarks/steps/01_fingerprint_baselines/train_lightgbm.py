#!/usr/bin/env python3
"""Train a validation-selected mutation-aware ECFP4 + LightGBM baseline.

The script deliberately mirrors ``train.py`` in this folder: it uses the
existing C797S train/validation/test CSVs, a 2,048-bit radius-2 Morgan
fingerprint plus the six EGFR mutation indicators, validation RMSE for model
selection, and writes metrics/predictions in the same format as the existing
random-forest and SVR results.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from scipy.stats import spearmanr

try:
    from lightgbm import LGBMRegressor, early_stopping
except ImportError as exc:
    raise SystemExit(
        "LightGBM is required. Install the version in "
        "the root requirements.txt or environment.yml first."
    ) from exc


MUTATION_COLUMNS = [
    "mut_baseline", "mut_l858r", "mut_t790m", "mut_c797s",
    "mut_exon19del", "mut_other",
]
METRIC_COLUMNS = ["split", "rmse", "mae", "r2", "spearman", "n_samples"]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_true - y_pred
    total = float(np.sum((y_true - np.mean(y_true)) ** 2))
    rho = spearmanr(y_true, y_pred).statistic
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - np.sum(residual ** 2) / total) if total > 1e-12 else float("nan"),
        "spearman": float(rho) if rho is not None else float("nan"),
    }


def fingerprint(smiles: str, n_bits: int, radius: int) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    vector = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    bits = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(vector, bits)
    return bits


def load_split(path: Path, n_bits: int, radius: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path).reset_index(drop=True)
    missing = {"smiles", "pIC50", *MUTATION_COLUMNS}.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    bits = np.vstack([fingerprint(s, n_bits, radius) for s in frame["smiles"]])
    mutation = frame[MUTATION_COLUMNS].to_numpy(dtype=np.float32)
    return frame, np.concatenate([bits, mutation], axis=1), frame["pIC50"].to_numpy(dtype=np.float64)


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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_bits", type=int, default=2048)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n_estimators", type=int, default=1000)
    parser.add_argument("--learning_rates", default="0.03,0.05")
    parser.add_argument("--num_leaves", default="7,15,31")
    parser.add_argument("--min_child_samples", default="5,10")
    parser.add_argument("--feature_fraction", default="0.7,1.0")
    parser.add_argument("--early_stopping_rounds", type=int, default=80)
    parser.add_argument("--n_jobs", type=int, default=-1)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    train_frame, x_train, y_train = load_split(Path(args.train_csv), args.n_bits, args.radius)
    val_frame, x_val, y_val = load_split(Path(args.val_csv), args.n_bits, args.radius)
    test_frame, x_test, y_test = load_split(Path(args.test_csv), args.n_bits, args.radius)

    candidates: list[dict[str, float | int]] = []
    best: tuple[float, dict[str, float | int], LGBMRegressor] | None = None
    for learning_rate in (float(v) for v in args.learning_rates.split(",")):
        for num_leaves in (int(v) for v in args.num_leaves.split(",")):
            for min_child_samples in (int(v) for v in args.min_child_samples.split(",")):
                for feature_fraction in (float(v) for v in args.feature_fraction.split(",")):
                    params: dict[str, float | int] = {
                        "n_estimators": args.n_estimators,
                        "learning_rate": learning_rate,
                        "num_leaves": num_leaves,
                        "min_child_samples": min_child_samples,
                        "feature_fraction": feature_fraction,
                    }
                    model = LGBMRegressor(
                        objective="regression", random_state=args.seed, n_jobs=args.n_jobs,
                        verbosity=-1, **params,
                    )
                    model.fit(
                        x_train, y_train, eval_set=[(x_val, y_val)], eval_metric="rmse",
                        callbacks=[early_stopping(args.early_stopping_rounds, verbose=False)],
                    )
                    val_scores = metrics(y_val, model.predict(x_val))
                    row = {**params, "best_iteration": int(model.best_iteration_ or args.n_estimators),
                           **{f"val_{key}": value for key, value in val_scores.items()}}
                    candidates.append(row)
                    if best is None or val_scores["rmse"] < best[0]:
                        best = (val_scores["rmse"], row, model)

    if best is None:
        raise RuntimeError("No LightGBM candidates were evaluated.")
    _, selected, model = best
    train_pred, val_pred, test_pred = model.predict(x_train), model.predict(x_val), model.predict(x_test)
    rows = []
    for split, y_true, y_pred in (("train", y_train, train_pred), ("val", y_val, val_pred), ("test", y_test, test_pred)):
        rows.append({"split": split, **metrics(y_true, y_pred), "n_samples": len(y_true)})
    pd.DataFrame(candidates).sort_values("val_rmse").to_csv(outdir / f"{args.run_name}_validation_grid.csv", index=False)
    pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(outdir / f"{args.run_name}_final_metrics.csv", index=False)
    save_predictions(outdir / f"{args.run_name}_final_train_predictions.csv", train_frame, y_train, train_pred)
    save_predictions(outdir / f"{args.run_name}_final_val_predictions.csv", val_frame, y_val, val_pred)
    save_predictions(outdir / f"{args.run_name}_final_test_predictions.csv", test_frame, y_test, test_pred)
    config = vars(args) | {
        "timestamp": datetime.now().isoformat(),
        "representation": "2048-bit radius-2 Morgan fingerprint (ECFP4) + six mutation indicators",
        "feature_dimension": int(x_train.shape[1]), "selection_metric": "validation RMSE",
        "selected_params": selected, "train_samples": len(y_train), "val_samples": len(y_val), "test_samples": len(y_test),
    }
    (outdir / f"{args.run_name}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Selected LightGBM parameters: {selected}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
