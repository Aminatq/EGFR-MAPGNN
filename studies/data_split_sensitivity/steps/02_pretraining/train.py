#!/usr/bin/env python3
"""
Stage 1 pretraining on the SDF-ready general EGFR dataset.

This script trains the deep mutation-conditioned 2D/3D GATv2 model on
non-C797S general EGFR ligand-context pairs, using target standardization
and validation RMSE for early stopping.
"""

import os
import json
import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.feature import build_dataset, NODE_DIM, EDGE_DIM, PHARM_DIM, MUT_DIM
from src.model import (
    EGFRPharmacophoreExperimentRegressor,
    EXPERIMENTS,
    count_parameters,
    settings_for_experiment,
)
from src.pharmacophore import apply_pharmacophore_scaler, fit_pharmacophore_scaler, scaler_to_lists


METRIC_COLUMNS = [
    "epoch",
    "train_loss",
    "train_rmse",
    "train_mae",
    "train_r2",
    "train_spearman",
    "val_loss",
    "val_rmse",
    "val_mae",
    "val_r2",
    "val_spearman",
    "lr",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def standardize_targets(data_list, mean: float, std: float) -> None:
    """Replace data.y with standardized y values in-place."""
    std = max(float(std), 1e-8)
    for data in data_list:
        data.y = (data.y - float(mean)) / float(std)


def get_target_stats(data_list):
    y = torch.cat([d.y.view(-1).cpu() for d in data_list]).numpy().astype(float)
    mean = float(np.mean(y))
    std = float(np.std(y))
    if std < 1e-8:
        std = 1.0
    return mean, std


def denormalize(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return values * float(std) + float(mean)


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(y_true, y_pred)
        if rho is None or np.isnan(rho):
            return float("nan")
        return float(rho)
    except Exception:
        # Fallback: Spearman = Pearson correlation of ranks
        rt = pd.Series(y_true).rank(method="average").to_numpy()
        rp = pd.Series(y_pred).rank(method="average").to_numpy()
        if np.std(rt) < 1e-12 or np.std(rp) < 1e-12:
            return float("nan")
        return float(np.corrcoef(rt, rp)[0, 1])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r2 = safe_r2(y_true, y_pred)
    spearman = safe_spearman(y_true, y_pred)
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "spearman": spearman,
    }


def make_loss(name: str):
    name = name.lower().strip()
    if name == "mse":
        return nn.MSELoss()
    if name in {"huber", "smoothl1", "smooth_l1"}:
        return nn.SmoothL1Loss(beta=1.0)
    raise ValueError(f"Unsupported loss: {name}. Use mse or huber.")


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip: float):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch)
        target = batch.y.view(-1)
        loss = criterion(pred, target)
        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, y_mean: float, y_std: float):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    preds = []
    trues = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        batch = batch.to(device)
        pred_norm = model(batch)
        target_norm = batch.y.view(-1)
        loss = criterion(pred_norm, target_norm)

        total_loss += float(loss.item())
        n_batches += 1

        pred = denormalize(pred_norm.detach().cpu().numpy(), y_mean, y_std)
        true = denormalize(target_norm.detach().cpu().numpy(), y_mean, y_std)
        preds.append(pred)
        trues.append(true)

    y_pred = np.concatenate(preds) if preds else np.asarray([])
    y_true = np.concatenate(trues) if trues else np.asarray([])
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(n_batches, 1)
    return metrics, y_true, y_pred


def save_predictions(path: str, meta_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    out = meta_df.copy().reset_index(drop=True)
    out["true_pIC50"] = y_true
    out["pred_pIC50"] = y_pred
    out["abs_error"] = np.abs(out["true_pIC50"] - out["pred_pIC50"])
    out.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--sdf_dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--run_name", default="stage1_general")
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--loss", default="huber", choices=["huber", "mse"])
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=2.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_train_rows", type=int, default=None)
    parser.add_argument("--max_val_rows", type=int, default=None)

    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.outdir)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    print("=" * 80)
    print("STAGE 1: GENERAL EGFR PRETRAINING")
    print("=" * 80)
    print(f"Device       : {device}")
    print(f"Train CSV    : {args.train_csv}")
    print(f"Val CSV      : {args.val_csv}")
    print(f"SDF dir      : {args.sdf_dir}")
    print(f"Output dir   : {args.outdir}")
    print(f"Run name     : {args.run_name}")
    print(f"Seed         : {args.seed}")
    print(f"Experiment   : {args.experiment}")
    print("=" * 80)

    print("\nBuilding training dataset...")
    train_data, train_meta, train_skipped = build_dataset(
        args.train_csv,
        args.sdf_dir,
        max_rows=args.max_train_rows,
        show_progress=True,
    )

    print("\nBuilding validation dataset...")
    val_data, val_meta, val_skipped = build_dataset(
        args.val_csv,
        args.sdf_dir,
        max_rows=args.max_val_rows,
        show_progress=True,
    )

    if len(train_data) == 0 or len(val_data) == 0:
        raise RuntimeError("Empty train or validation dataset after feature building.")

    # Save skipped reports, even if empty.
    train_skipped.to_csv(os.path.join(args.outdir, f"{args.run_name}_train_skipped.csv"), index=False)
    val_skipped.to_csv(os.path.join(args.outdir, f"{args.run_name}_val_skipped.csv"), index=False)

    print("\nDataset sizes:")
    print(f"Train samples : {len(train_data):,}")
    print(f"Val samples   : {len(val_data):,}")
    print(f"Train skipped : {len(train_skipped):,}")
    print(f"Val skipped   : {len(val_skipped):,}")

    pharm_mean, pharm_std = fit_pharmacophore_scaler(train_data)
    apply_pharmacophore_scaler(train_data, pharm_mean, pharm_std)
    apply_pharmacophore_scaler(val_data, pharm_mean, pharm_std)
    pharm_scaler = scaler_to_lists(pharm_mean, pharm_std)
    print("\nPharmacophore standardization fitted on Stage-1 training data only.")

    y_mean, y_std = get_target_stats(train_data)
    print("\nTarget standardization from training set:")
    print(f"pIC50 mean = {y_mean:.6f}")
    print(f"pIC50 std  = {y_std:.6f}")

    standardize_targets(train_data, y_mean, y_std)
    standardize_targets(val_data, y_mean, y_std)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    model = EGFRPharmacophoreExperimentRegressor(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        **settings_for_experiment(args.experiment),
    ).to(device)

    print("\nModel:")
    print(f"Experiment = {args.experiment}")
    print(f"NODE_DIM   = {NODE_DIM}")
    print(f"EDGE_DIM   = {EDGE_DIM}")
    print(f"PHARM_DIM  = {PHARM_DIM}")
    print(f"MUT_DIM    = {MUT_DIM}")
    print(f"Fusion dim = {model.fusion_dim}")
    print(f"Parameters = {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6,
    )

    criterion = make_loss(args.loss)

    best_val_rmse = float("inf")
    best_epoch = 0
    patience_counter = 0
    log_rows = []

    checkpoint_path = os.path.join(args.outdir, f"{args.run_name}_best.pt")
    last_checkpoint_path = os.path.join(args.outdir, f"{args.run_name}_last.pt")
    log_path = os.path.join(args.outdir, f"{args.run_name}_training_log.csv")
    config_path = os.path.join(args.outdir, f"{args.run_name}_config.json")

    config = vars(args).copy()
    config.update({
        "timestamp": datetime.now().isoformat(),
        "node_dim": NODE_DIM,
        "edge_dim": EDGE_DIM,
        "pharm_dim": PHARM_DIM,
        "mutation_dim": MUT_DIM,
        "fusion_dim": model.fusion_dim,
        "n_parameters": count_parameters(model),
        "y_mean": y_mean,
        "y_std": y_std,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        **pharm_scaler,
    })

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print("\nTraining...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            grad_clip=args.grad_clip,
        )

        scheduler.step(epoch)

        train_metrics, _, _ = evaluate(model, train_loader, criterion, device, y_mean, y_std)
        val_metrics, val_true, val_pred = evaluate(model, val_loader, criterion, device, y_mean, y_std)

        lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_rmse": train_metrics["rmse"],
            "train_mae": train_metrics["mae"],
            "train_r2": train_metrics["r2"],
            "train_spearman": train_metrics["spearman"],
            "val_loss": val_metrics["loss"],
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
            "val_r2": val_metrics["r2"],
            "val_spearman": val_metrics["spearman"],
            "lr": lr,
        }
        log_rows.append(row)
        pd.DataFrame(log_rows, columns=METRIC_COLUMNS).to_csv(log_path, index=False)

        print(
            f"Epoch {epoch:03d} | "
            f"Train RMSE {train_metrics['rmse']:.4f} MAE {train_metrics['mae']:.4f} R2 {train_metrics['r2']:.4f} | "
            f"Val RMSE {val_metrics['rmse']:.4f} MAE {val_metrics['mae']:.4f} R2 {val_metrics['r2']:.4f} Spearman {val_metrics['spearman']:.4f} | "
            f"LR {lr:.2e}"
        )

        improved = val_metrics["rmse"] < (best_val_rmse - args.min_delta)

        if improved:
            best_val_rmse = val_metrics["rmse"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_val_rmse": best_val_rmse,
                    "val_metrics": val_metrics,
                    "train_metrics": train_metrics,
                    "config": config,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    **pharm_scaler,
                },
                checkpoint_path,
            )

            save_predictions(
                os.path.join(args.outdir, f"{args.run_name}_best_val_predictions.csv"),
                val_meta,
                val_true,
                val_pred,
            )

            print(f"  ✓ Saved best model: {checkpoint_path}")
        else:
            patience_counter += 1

        # Always save last model, useful if job stops after epoch.
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_rmse": best_val_rmse,
                "best_epoch": best_epoch,
                "config": config,
                "y_mean": y_mean,
                "y_std": y_std,
                **pharm_scaler,
            },
            last_checkpoint_path,
        )

        if patience_counter >= args.patience:
            print(
                f"\nEarly stopping at epoch {epoch}. "
                f"Best val RMSE = {best_val_rmse:.4f} at epoch {best_epoch}."
            )
            break

    print("\n" + "=" * 80)
    print("STAGE 1 COMPLETE")
    print("=" * 80)
    print(f"Best epoch    : {best_epoch}")
    print(f"Best val RMSE : {best_val_rmse:.4f}")
    print(f"Best model    : {checkpoint_path}")
    print(f"Training log  : {log_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
