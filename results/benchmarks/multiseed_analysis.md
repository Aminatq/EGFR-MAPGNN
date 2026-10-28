# Three-seed benchmark and transfer-learning analysis

## Design

This analysis evaluates group-random and scaffold-disjoint C797S partitions generated with split seeds 42, 123, and 2024. Random forest, support vector regression (SVR), and LightGBM used a 2,048-bit radius-2 Morgan fingerprint (ECFP4) concatenated with the same six-dimensional mutation-context vector used by EGFR-MAPGNN. Hyperparameters were selected on the validation partition by RMSE before a single evaluation on the held-out test partition.

The pretrained and direct C797S-only neural conditions used identical C797S training, validation, and test partitions, the same 1,655,041-parameter EGFR-MAPGNN architecture, and all parameters trainable. Their intended difference was initialization from Stage 1 general-EGFR weights or random weights.

## Test performance across data-split seeds

Values are mean ± sample standard deviation across the three data-split seeds. RMSE and MAE are in pIC50 units.

| Split strategy | Method | RMSE | MAE | R² | Spearman ρ |
|---|---|---:|---:|---:|---:|
| Group-random | ECFP4 + mutation random forest | 0.686 ± 0.035 | 0.474 ± 0.013 | 0.737 ± 0.038 | 0.836 ± 0.037 |
| Group-random | ECFP4 + mutation LightGBM | 0.712 ± 0.020 | 0.477 ± 0.010 | 0.717 ± 0.035 | 0.836 ± 0.029 |
| Group-random | ECFP4 + mutation SVR | 0.778 ± 0.037 | 0.562 ± 0.016 | 0.660 ± 0.059 | 0.812 ± 0.047 |
| Group-random | Pretrained EGFR-MAPGNN, all layers trainable | 0.786 ± 0.024 | 0.577 ± 0.012 | 0.653 ± 0.056 | 0.808 ± 0.040 |
| Group-random | Direct C797S EGFR-MAPGNN | 0.937 ± 0.045 | 0.721 ± 0.054 | 0.511 ± 0.049 | 0.729 ± 0.013 |

| Split strategy | Method | RMSE | MAE | R² | Spearman ρ |
|---|---|---:|---:|---:|---:|
| Scaffold-disjoint | ECFP4 + mutation random forest | 0.740 ± 0.021 | 0.579 ± 0.012 | 0.739 ± 0.075 | 0.865 ± 0.030 |
| Scaffold-disjoint | ECFP4 + mutation LightGBM | 0.765 ± 0.018 | 0.599 ± 0.010 | 0.721 ± 0.081 | 0.845 ± 0.041 |
| Scaffold-disjoint | ECFP4 + mutation SVR | 0.813 ± 0.076 | 0.642 ± 0.064 | 0.691 ± 0.056 | 0.847 ± 0.033 |
| Scaffold-disjoint | Pretrained EGFR-MAPGNN, all layers trainable | 0.845 ± 0.147 | 0.666 ± 0.118 | 0.636 ± 0.222 | 0.771 ± 0.108 |
| Scaffold-disjoint | Direct C797S EGFR-MAPGNN | 1.020 ± 0.233 | 0.824 ± 0.214 | 0.492 ± 0.226 | 0.710 ± 0.144 |

## Interpretation

The mutation-aware random forest gave the lowest mean RMSE in both validation settings. LightGBM was the next strongest conventional baseline by mean RMSE. Stage 1 pretraining reduced the mean neural-model RMSE from 0.937 to 0.786 under group-random splitting and from 1.020 to 0.845 under scaffold-disjoint splitting, relative to matched direct C797S-only training. These results show a benefit of transfer learning for the neural architecture while placing its performance in context of strong fingerprint baselines.

## Included source records

`per_seed_test_metrics.csv` contains the seed-specific test metrics. `mean_sd_test_metrics.csv` contains the corresponding mean and sample standard deviation. The six compact LightGBM train/validation/test metric files are retained in `lightgbm_metrics/`; large prediction files are intentionally excluded.
