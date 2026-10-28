#!/usr/bin/env python3
"""Train EGFR-MAPGNN directly on C797S data without Stage 1 pretraining.

The architecture, target handling, loss, scheduler, early stopping, and output
format match the main Stage 2 script. The only intentional difference is that
the model starts from random initialization and all layers are trainable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature import EDGE_DIM, MUT_DIM, NODE_DIM, PHARM_DIM, build_dataset
from src.model import EGFRMutationGATv2Regressor, count_parameters


def load_stage2_helpers():
    """Import shared metric/training helpers without invoking its CLI."""
    source = PROJECT_ROOT / "steps" / "06_finetuning" / "train.py"
    spec = importlib.util.spec_from_file_location("mapgnn_stage2_helpers", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared Stage 2 helpers from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--sdf_dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--run_name", default="direct_c797s")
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
    args = parser.parse_args()

    h = load_stage2_helpers()
    h.set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    print("=" * 80)
    print("DIRECT C797S TRAINING: NO STAGE 1 PRETRAINING")
    print("=" * 80)
    print(f"Device     : {device}")
    print(f"Train CSV  : {args.train_csv}")
    print(f"Val CSV    : {args.val_csv}")
    print(f"Test CSV   : {args.test_csv}")
    print(f"SDF dir    : {args.sdf_dir}")
    print(f"Output dir : {outdir}")

    train_data, train_meta, train_skipped = build_dataset(args.train_csv, args.sdf_dir, show_progress=True)
    val_data, val_meta, val_skipped = build_dataset(args.val_csv, args.sdf_dir, show_progress=True)
    test_data, test_meta, test_skipped = build_dataset(args.test_csv, args.sdf_dir, show_progress=True)
    if not train_data or not val_data or not test_data:
        raise RuntimeError("Empty train, validation, or test data after feature construction.")

    train_skipped.to_csv(outdir / f"{args.run_name}_train_skipped.csv", index=False)
    val_skipped.to_csv(outdir / f"{args.run_name}_val_skipped.csv", index=False)
    test_skipped.to_csv(outdir / f"{args.run_name}_test_skipped.csv", index=False)

    y_mean, y_std = h.get_target_stats(train_data)
    h.standardize_targets(train_data, y_mean, y_std)
    h.standardize_targets(val_data, y_mean, y_std)
    h.standardize_targets(test_data, y_mean, y_std)

    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_data, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)

    model = EGFRMutationGATv2Regressor(
        hidden_dim=args.hidden_dim, dropout=args.dropout, use_pharm=True, use_mut=True
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    criterion = h.make_loss(args.loss)

    config = vars(args).copy()
    config.update({
        "timestamp": datetime.now().isoformat(),
        "training_regime": "direct_c797s_from_random_initialization",
        "stage1_checkpoint": None,
        "freeze_gnn_layers": 0,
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
    })
    with (outdir / f"{args.run_name}_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    print(f"Total/trainable parameters: {config['n_total_parameters']:,}/{config['n_trainable_parameters']:,}")
    best_val_rmse, best_epoch, patience_counter = float("inf"), 0, 0
    log_rows = []
    best_path = outdir / f"{args.run_name}_best.pt"
    last_path = outdir / f"{args.run_name}_last.pt"
    log_path = outdir / f"{args.run_name}_training_log.csv"

    for epoch in range(1, args.epochs + 1):
        train_loss = h.train_one_epoch(model, train_loader, optimizer, criterion, device, args.grad_clip)
        scheduler.step(epoch)
        train_metrics, _, _ = h.evaluate(model, train_loader, criterion, device, y_mean, y_std)
        val_metrics, val_true, val_pred = h.evaluate(model, val_loader, criterion, device, y_mean, y_std)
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
            "lr": optimizer.param_groups[0]["lr"],
        }
        log_rows.append(row)
        pd.DataFrame(log_rows, columns=h.METRIC_COLUMNS).to_csv(log_path, index=False)
        print(
            f"Epoch {epoch:03d} | Train RMSE {row['train_rmse']:.4f} | "
            f"Val RMSE {row['val_rmse']:.4f} | LR {row['lr']:.2e}"
        )

        if val_metrics["rmse"] < best_val_rmse - args.min_delta:
            best_val_rmse, best_epoch, patience_counter = val_metrics["rmse"], epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_rmse": best_val_rmse,
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "config": config,
                "y_mean": y_mean,
                "y_std": y_std,
                "training_regime": "direct_c797s_from_random_initialization",
            }, best_path)
            h.save_predictions(outdir / f"{args.run_name}_best_val_predictions.csv", val_meta, val_true, val_pred)
        else:
            patience_counter += 1

        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_rmse": best_val_rmse,
            "best_epoch": best_epoch,
            "config": config,
            "y_mean": y_mean,
            "y_std": y_std,
            "training_regime": "direct_c797s_from_random_initialization",
        }, last_path)
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}; best validation RMSE {best_val_rmse:.4f} at epoch {best_epoch}.")
            break

    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    final_rows = []
    for split, loader, meta in [
        ("train", train_loader, train_meta),
        ("val", val_loader, val_meta),
        ("test", test_loader, test_meta),
    ]:
        split_metrics, true_values, predicted_values = h.evaluate(
            model, loader, criterion, device, y_mean, y_std
        )
        final_rows.append({"split": split, **split_metrics})
        h.save_predictions(outdir / f"{args.run_name}_final_{split}_predictions.csv", meta, true_values, predicted_values)
    pd.DataFrame(final_rows).to_csv(outdir / f"{args.run_name}_final_metrics.csv", index=False)
    print(pd.DataFrame(final_rows).to_string(index=False))


if __name__ == "__main__":
    main()

