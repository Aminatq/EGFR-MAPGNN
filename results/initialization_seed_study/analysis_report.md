# Group-random seed-42 initialization-seed analysis

All models used the same group-random seed-42 C797S test partition. Training seeds 42, 123, and 2024 quantify initialization and optimization variability.

## Per-training-seed test metrics

| training_seed | rmse | mae | r2 | spearman |
| --- | --- | --- | --- | --- |
| 42.0000 | 0.7885 | 0.5936 | 0.6862 | 0.8347 |
| 123.0000 | 0.7904 | 0.5883 | 0.6846 | 0.8277 |
| 2024.0000 | 0.7389 | 0.5580 | 0.7244 | 0.8393 |

## Mean, standard deviation, and compound-clustered bootstrap confidence intervals

| metric | mean | sample_sd | three_seed_ensemble | lower_95 | upper_95 |
| --- | --- | --- | --- | --- | --- |
| rmse | 0.7726 | 0.0292 | 0.7528 | 0.6122 | 0.9019 |
| mae | 0.5800 | 0.0192 | 0.5596 | 0.4651 | 0.6680 |
| r2 | 0.6984 | 0.0225 | 0.7140 | 0.5584 | 0.8153 |
| spearman | 0.8339 | 0.0058 | 0.8441 | 0.7423 | 0.9033 |

Bootstrap intervals use the three-seed prediction ensemble and resample unique compounds while retaining their associated mutation-context records.
