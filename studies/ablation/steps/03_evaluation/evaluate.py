#!/usr/bin/env python3
"""Evaluate a fine-tuned neural EGFR-MAPGNN checkpoint."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature import build_dataset
from src.model import EGFRMutationGATv2Regressor, flags_for_variant


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--sdf_dir", required=True)
    parser.add_argument("--output_dir", default="outputs/evaluation")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    variant = config.get("variant")
    if variant is None:
        raise ValueError("Checkpoint does not record an ablation variant.")
    model = EGFRMutationGATv2Regressor(
        hidden_dim=int(config.get("hidden_dim", 128)),
        dropout=float(config.get("dropout", 0.30)),
        **flags_for_variant(variant),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data, metadata, skipped = build_dataset(args.test_csv, args.sdf_dir)
    if not data:
        raise RuntimeError("No valid test samples were constructed.")

    y_mean = float(checkpoint["y_mean"])
    y_std = float(checkpoint["y_std"])
    true_values = np.asarray([float(item.y.item()) for item in data])
    for item in data:
        item.y = (item.y - y_mean) / max(y_std, 1e-8)

    predictions = []
    loader = DataLoader(data, batch_size=args.batch, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            normalized = model(batch.to(device)).cpu().numpy()
            predictions.append(normalized * y_std + y_mean)

    predicted_values = np.concatenate(predictions)
    result = metrics(true_values, predicted_values)

    pd.DataFrame([result]).to_csv(output_dir / "metrics.csv", index=False)
    prediction_table = metadata.reset_index(drop=True).copy()
    prediction_table["true_pIC50"] = true_values
    prediction_table["pred_pIC50"] = predicted_values
    prediction_table["absolute_error"] = np.abs(true_values - predicted_values)
    prediction_table.to_csv(output_dir / "predictions.csv", index=False)
    skipped.to_csv(output_dir / "skipped.csv", index=False)

    print(f"Variant: {variant}")
    print(pd.DataFrame([result]).to_string(index=False))


if __name__ == "__main__":
    main()
