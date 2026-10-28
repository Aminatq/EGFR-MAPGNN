#!/usr/bin/env bash
set -euo pipefail

python ablation_study/steps/02_finetuning/train.py \
  --variant full \
  --train_csv data/splits/c797s_group_random_seed42_train.csv \
  --val_csv data/splits/c797s_group_random_seed42_val.csv \
  --test_csv data/splits/c797s_group_random_seed42_test.csv \
  --sdf_dir data/sdf/c797s \
  --stage1_ckpt initialization_seed_study/outputs/group_random_seed42/train_seed2024/stage1/stage1_full_group_random_seed42_train_seed2024_best.pt \
  --outdir initialization_seed_study/outputs/group_random_seed42/train_seed2024/stage2 \
  --run_name stage2_full_group_random_seed42_train_seed2024 \
  --seed 2024 \
  --epochs 200 \
  --batch 32 \
  --lr 1e-4 \
  --weight_decay 5e-4 \
  --dropout 0.30 \
  --loss huber \
  --patience 40 \
  --min_delta 1e-4 \
  --grad_clip 2.0 \
  --freeze_gnn_layers 2 \
  --device cuda
