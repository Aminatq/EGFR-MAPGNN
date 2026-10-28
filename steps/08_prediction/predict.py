#!/usr/bin/env python3
"""Predict pIC50 directly with the fine-tuned neural regression head."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature import MUTATION_COLS, build_dataset
from src.model import EGFRMutationGATv2Regressor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--sdf_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_csv", default="outputs/predictions/predictions.csv")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    frame = pd.read_csv(args.input_csv)
    for required in ("smiles", "sdf_file"):
        if required not in frame.columns:
            raise ValueError(f"Input CSV is missing required column: {required}")

    if not any(column in frame.columns for column in MUTATION_COLS):
        for column in MUTATION_COLS:
            frame[column] = 0.0
        frame["mut_c797s"] = 1.0
    else:
        for column in MUTATION_COLS:
            if column not in frame.columns:
                frame[column] = 0.0

    frame["pIC50"] = 0.0
    temporary_input = Path(args.output_csv).with_suffix(".input.tmp.csv")
    temporary_input.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(temporary_input, index=False)

    try:
        data, metadata, skipped = build_dataset(str(temporary_input), args.sdf_dir)
    finally:
        temporary_input.unlink(missing_ok=True)

    if not data:
        raise RuntimeError("No valid molecules were constructed for prediction.")

    device = torch.device(
        args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    model = EGFRMutationGATv2Regressor(
        hidden_dim=int(config.get("hidden_dim", 128)),
        dropout=float(config.get("dropout", 0.30)),
        use_pharm=True,
        use_mut=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_mean = float(checkpoint["y_mean"])
    y_std = float(checkpoint["y_std"])
    predictions = []
    loader = DataLoader(data, batch_size=args.batch, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            normalized = model(batch.to(device)).cpu().numpy()
            predictions.append(normalized * y_std + y_mean)

    predicted_pic50 = np.concatenate(predictions)
    output = metadata.reset_index(drop=True).copy()
    output["pred_pIC50"] = predicted_pic50
    output["pred_IC50_nM"] = np.power(10.0, 9.0 - predicted_pic50)
    output = output.sort_values("pred_pIC50", ascending=False).reset_index(drop=True)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    skipped.to_csv(output_path.with_name(output_path.stem + "_skipped.csv"), index=False)
    print(f"Saved {len(output):,} predictions to {output_path}")


if __name__ == "__main__":
    main()
