# Benchmark and transfer-learning experiments

This folder contains the scripts used for the completed benchmark and matched transfer-learning analyses reported in the manuscript. Scripts do not run automatically.

## Comparison design

For each group-random or scaffold-disjoint split seed, every method used the same C797S training, validation, and held-out test partitions. Random forest, support vector regression (SVR), and LightGBM used a 2,048-bit radius-2 Morgan fingerprint (ECFP4) concatenated with the six EGFR mutation indicators. Their hyperparameters were selected using validation RMSE only.

The matched direct-training control used the complete EGFR-MAPGNN architecture and Stage 2 training settings but began from random weights. The pretrained and direct controls retained all 1,655,041 parameters as trainable; initialization from the Stage 1 general-EGFR checkpoint or random weights was the intended difference.

## Scripts

- `steps/01_fingerprint_baselines/train.py`: validation-selected ECFP4-plus-mutation random-forest and SVR baselines.
- `steps/01_fingerprint_baselines/train_lightgbm.py`: validation-selected ECFP4-plus-mutation LightGBM baseline.
- `steps/02_direct_c797s_training/train.py`: matched direct C797S-only neural control.
- `steps/03_analysis/summarize_multiseed.py`: summarizes completed seed-specific benchmark outputs.

The compact completed results are in [`../../results/benchmarks/`](../../results/benchmarks/). The root environment files include the required `scikit-learn` and `lightgbm` dependencies.
