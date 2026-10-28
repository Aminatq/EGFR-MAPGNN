#!/usr/bin/env python3
"""
Stage 2 fine-tuning on the SDF-ready C797S-containing EGFR dataset.

Loads the Stage-1 general EGFR pretrained GATv2 model and adapts it to
C797S-containing ligand-mutation context pairs. Checkpoint selection uses
validation RMSE only; the test set is evaluated once at the end using the
best validation checkpoint.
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
from src.pharmacophore import apply_pharmacophore_scaler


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


def save_predictions(path: str, meta_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    out = meta_df.copy().reset_index(drop=True)
    out["true_pIC50"] = y_true
    out["pred_pIC50"] = y_pred
    out["abs_error"] = np.abs(out["true_pIC50"] - out["pred_pIC50"])
    out.to_csv(path, index=False)


def freeze_for_finetuning(model, freeze_gnn_layers: int = 0, freeze_node_edge_encoders: bool = False,
                          freeze_pharm: bool = False, freeze_mutation: bool = False) -> None:
    """Optionally freeze pretrained blocks for small-data fine-tuning."""
    if freeze_node_edge_encoders and model.use_graph:
        for p in model.node_encoder.parameters():
            p.requires_grad = False
        for p in model.edge_encoder.parameters():
            p.requires_grad = False

    freeze_gnn_layers = max(0, int(freeze_gnn_layers))
    if model.use_graph:
        for i in range(min(freeze_gnn_layers, len(model.gnn_layers))):
            for p in model.gnn_layers[i].parameters():
                p.requires_grad = False
            for p in model.gnn_norms[i].parameters():
                p.requires_grad = False

    if freeze_pharm and model.use_pharm:
        for p in model.pharma_encoder.parameters():
            p.requires_grad = False

    if freeze_mutation and model.use_mut:
        for p in model.mutation_encoder.parameters():
            p.requires_grad = False


def count_trainable_by_block(model) -> pd.DataFrame:
    rows = []
    blocks = [("regressor", model.regressor)]
    if model.use_graph:
        blocks[0:0] = [("node_encoder", model.node_encoder), ("edge_encoder", model.edge_encoder),
                       ("gnn_layers", model.gnn_layers), ("gnn_norms", model.gnn_norms)]
    if model.use_pharm:
        blocks.insert(-1, ("pharma_encoder", model.pharma_encoder))
    if model.use_mut:
        blocks.insert(-1, ("mutation_encoder", model.mutation_encoder))
    for name, module in blocks:
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        rows.append({"block": name, "total_params": total, "trainable_params": trainable})
    if getattr(model, "use_pharm_gate", False):
        gate = model.pharm_gate_logits
        rows.append({
            "block": "pharmacophore_gate",
            "total_params": gate.numel(),
            "trainable_params": gate.numel() if gate.requires_grad else 0,
        })
    return pd.DataFrame(rows)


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
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip,
            )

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


def load_pretrained(model, checkpoint_path: str, device, expected_experiment: str):
    ckpt = torch.load(checkpoint_path, map_location=device)
    checkpoint_experiment = ckpt.get("config", {}).get("experiment")
    if checkpoint_experiment != expected_experiment:
        raise ValueError(
            f"Stage-1 checkpoint experiment is '{checkpoint_experiment}', but Stage 2 requested "
            f"'{expected_experiment}'. Each experiment must use its matching Stage-1 checkpoint."
        )
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    return ckpt, [], []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--sdf_dir", required=True)
    parser.add_argument("--stage1_ckpt", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--run_name", default="stage2_c797s")
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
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
    parser.add_argument("--max_test_rows", type=int, default=None)

    parser.add_argument("--freeze_gnn_layers", type=int, default=2)
    parser.add_argument("--freeze_node_edge_encoders", action="store_true")
    parser.add_argument("--freeze_pharm", action="store_true")
    parser.add_argument("--freeze_mutation", action="store_true")

    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.outdir)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    print("=" * 80)
    print("STAGE 2: C797S FINE-TUNING")
    print("=" * 80)
    print(f"Device       : {device}")
    print(f"Train CSV    : {args.train_csv}")
    print(f"Val CSV      : {args.val_csv}")
    print(f"Test CSV     : {args.test_csv}")
    print(f"SDF dir      : {args.sdf_dir}")
    print(f"Stage1 ckpt  : {args.stage1_ckpt}")
    print(f"Output dir   : {args.outdir}")
    print(f"Run name     : {args.run_name}")
    print(f"Seed         : {args.seed}")
    print(f"Experiment   : {args.experiment}")
    print("=" * 80)

    print("\nBuilding C797S training dataset...")
    train_data, train_meta, train_skipped = build_dataset(
        args.train_csv, args.sdf_dir, max_rows=args.max_train_rows, show_progress=True
    )

    print("\nBuilding C797S validation dataset...")
    val_data, val_meta, val_skipped = build_dataset(
        args.val_csv, args.sdf_dir, max_rows=args.max_val_rows, show_progress=True
    )

    print("\nBuilding C797S test dataset...")
    test_data, test_meta, test_skipped = build_dataset(
        args.test_csv, args.sdf_dir, max_rows=args.max_test_rows, show_progress=True
    )

    if len(train_data) == 0 or len(val_data) == 0 or len(test_data) == 0:
        raise RuntimeError("Empty train/validation/test dataset after feature building.")

    train_skipped.to_csv(os.path.join(args.outdir, f"{args.run_name}_train_skipped.csv"), index=False)
    val_skipped.to_csv(os.path.join(args.outdir, f"{args.run_name}_val_skipped.csv"), index=False)
    test_skipped.to_csv(os.path.join(args.outdir, f"{args.run_name}_test_skipped.csv"), index=False)

    print("\nDataset sizes:")
    print(f"Train samples : {len(train_data):,}")
    print(f"Val samples   : {len(val_data):,}")
    print(f"Test samples  : {len(test_data):,}")
    print(f"Train skipped : {len(train_skipped):,}")
    print(f"Val skipped   : {len(val_skipped):,}")
    print(f"Test skipped  : {len(test_skipped):,}")

    stage1_scaler = torch.load(args.stage1_ckpt, map_location="cpu")
    if "pharm_mean" not in stage1_scaler or "pharm_std" not in stage1_scaler:
        raise ValueError("Stage-1 checkpoint does not contain pharmacophore scaling statistics.")
    pharm_mean = stage1_scaler["pharm_mean"]
    pharm_std = stage1_scaler["pharm_std"]
    apply_pharmacophore_scaler(train_data, pharm_mean, pharm_std)
    apply_pharmacophore_scaler(val_data, pharm_mean, pharm_std)
    apply_pharmacophore_scaler(test_data, pharm_mean, pharm_std)
    print("\nApplied the Stage-1 training pharmacophore scaler to all Stage-2 partitions.")

    y_mean, y_std = get_target_stats(train_data)
    print("\nTarget standardization from C797S training set:")
    print(f"pIC50 mean = {y_mean:.6f}")
    print(f"pIC50 std  = {y_std:.6f}")

    standardize_targets(train_data, y_mean, y_std)
    standardize_targets(val_data, y_mean, y_std)
    standardize_targets(test_data, y_mean, y_std)

    train_loader = DataLoader(
        train_data, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, drop_last=False,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, drop_last=False,
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, drop_last=False,
    )

    model = EGFRPharmacophoreExperimentRegressor(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        **settings_for_experiment(args.experiment),
    ).to(device)

    stage1_ckpt, missing, unexpected = load_pretrained(model, args.stage1_ckpt, device, args.experiment)

    print("\nLoaded Stage-1 checkpoint:")
    print(f"  epoch          : {stage1_ckpt.get('epoch', 'NA')}")
    print(f"  best_val_rmse  : {stage1_ckpt.get('best_val_rmse', 'NA')}")
    print(f"  missing keys   : {len(missing)}")
    print(f"  unexpected keys: {len(unexpected)}")
    if missing:
        print("  Missing key preview:", list(missing)[:5])
    if unexpected:
        print("  Unexpected key preview:", list(unexpected)[:5])

    freeze_for_finetuning(
        model,
        freeze_gnn_layers=args.freeze_gnn_layers,
        freeze_node_edge_encoders=args.freeze_node_edge_encoders,
        freeze_pharm=args.freeze_pharm,
        freeze_mutation=args.freeze_mutation,
    )

    block_params = count_trainable_by_block(model)
    block_params_path = os.path.join(args.outdir, f"{args.run_name}_trainable_params_by_block.csv")
    block_params.to_csv(block_params_path, index=False)

    print("\nModel:")
    print(f"Experiment = {args.experiment}")
    print(f"NODE_DIM   = {NODE_DIM}")
    print(f"EDGE_DIM   = {EDGE_DIM}")
    print(f"PHARM_DIM  = {PHARM_DIM}")
    print(f"MUT_DIM    = {MUT_DIM}")
    print(f"Fusion dim = {model.fusion_dim}")
    print(f"Total parameters     = {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters = {count_parameters(model):,}")
    print("\nTrainable parameters by block:")
    print(block_params.to_string(index=False))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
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
        "n_total_parameters": sum(p.numel() for p in model.parameters()),
        "n_trainable_parameters": count_parameters(model),
        "y_mean": y_mean,
        "y_std": y_std,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "test_samples": len(test_data),
        "stage1_checkpoint_epoch": stage1_ckpt.get("epoch", None),
        "stage1_best_val_rmse": stage1_ckpt.get("best_val_rmse", None),
        "pharm_mean": list(pharm_mean),
        "pharm_std": list(pharm_std),
    })

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print("\nFine-tuning...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, grad_clip=args.grad_clip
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
                    "stage1_ckpt": args.stage1_ckpt,
                    "pharm_mean": list(pharm_mean),
                    "pharm_std": list(pharm_std),
                },
                checkpoint_path,
            )

            save_predictions(
                os.path.join(args.outdir, f"{args.run_name}_best_val_predictions.csv"),
                val_meta, val_true, val_pred,
            )

            print(f"  ✓ Saved best model: {checkpoint_path}")
        else:
            patience_counter += 1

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
                "stage1_ckpt": args.stage1_ckpt,
                "pharm_mean": list(pharm_mean),
                "pharm_std": list(pharm_std),
            },
            last_checkpoint_path,
        )

        if patience_counter >= args.patience:
            print(
                f"\nEarly stopping at epoch {epoch}. "
                f"Best val RMSE = {best_val_rmse:.4f} at epoch {best_epoch}."
            )
            break

    # Load best checkpoint and evaluate once on train/val/test.
    print("\nLoading best Stage-2 model for final evaluation...")
    best_ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    final_train_metrics, train_true, train_pred = evaluate(model, train_loader, criterion, device, y_mean, y_std)
    final_val_metrics, val_true, val_pred = evaluate(model, val_loader, criterion, device, y_mean, y_std)
    final_test_metrics, test_true, test_pred = evaluate(model, test_loader, criterion, device, y_mean, y_std)

    final_metrics = pd.DataFrame([
        {"split": "train", **final_train_metrics},
        {"split": "val", **final_val_metrics},
        {"split": "test", **final_test_metrics},
    ])

    final_metrics_path = os.path.join(args.outdir, f"{args.run_name}_final_metrics.csv")
    final_metrics.to_csv(final_metrics_path, index=False)

    save_predictions(os.path.join(args.outdir, f"{args.run_name}_final_train_predictions.csv"), train_meta, train_true, train_pred)
    save_predictions(os.path.join(args.outdir, f"{args.run_name}_final_val_predictions.csv"), val_meta, val_true, val_pred)
    save_predictions(os.path.join(args.outdir, f"{args.run_name}_final_test_predictions.csv"), test_meta, test_true, test_pred)

    print("\n" + "=" * 80)
    print("STAGE 2 COMPLETE")
    print("=" * 80)
    print(f"Best epoch    : {best_epoch}")
    print(f"Best val RMSE : {best_val_rmse:.4f}")
    print(f"Best model    : {checkpoint_path}")
    print(f"Training log  : {log_path}")
    print(f"Final metrics : {final_metrics_path}")
    print("\nFinal metrics:")
    print(final_metrics.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
