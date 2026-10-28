#!/usr/bin/env bash
set -euo pipefail

python ablation_study/steps/01_pretraining/train.py \
  --variant full \
  --train_csv data/splits/general_egfr_group_random_seed42_train.csv \
  --val_csv data/splits/general_egfr_group_random_seed42_val.csv \
  --sdf_dir data/sdf/general \
  --outdir initialization_seed_study/outputs/group_random_seed42/train_seed2024/stage1 \
  --run_name stage1_full_group_random_seed42_train_seed2024 \
  --seed 2024 \
  --epochs 200 \
  --batch 64 \
  --lr 5e-4 \
  --weight_decay 5e-4 \
  --dropout 0.30 \
  --loss huber \
  --patience 40 \
  --min_delta 1e-4 \
  --grad_clip 2.0 \
  --device cuda
