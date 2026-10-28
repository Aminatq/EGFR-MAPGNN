#!/usr/bin/env bash
set -euo pipefail

python ablation_study/steps/03_evaluation/evaluate.py \
  --checkpoint initialization_seed_study/outputs/group_random_seed42/train_seed2024/stage2/stage2_full_group_random_seed42_train_seed2024_best.pt \
  --test_csv data/splits/c797s_group_random_seed42_test.csv \
  --sdf_dir data/sdf/c797s \
  --output_dir initialization_seed_study/outputs/group_random_seed42/train_seed2024/evaluation \
  --batch 64 \
  --device cuda
