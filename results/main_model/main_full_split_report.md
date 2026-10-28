# Original full EGFR-MAPGNN split-sensitivity analysis

The architecture and training seed are fixed. Only the split method and split seed change.

## Per-split results

| model | split_method | split_seed | training_seed | rmse | mae | r2 | spearman |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main_full | group_random | 42 | 42 | 0.7885 | 0.5936 | 0.6862 | 0.8347 |
| main_full | group_random | 123 | 42 | 0.7296 | 0.5464 | 0.7071 | 0.8259 |
| main_full | group_random | 2024 | 42 | 0.7977 | 0.5726 | 0.6059 | 0.7958 |
| main_full | scaffold | 42 | 42 | 0.7582 | 0.5856 | 0.7526 | 0.8319 |
| main_full | scaffold | 123 | 42 | 0.8317 | 0.6719 | 0.7327 | 0.8003 |
| main_full | scaffold | 2024 | 42 | 1.0505 | 0.8262 | 0.3335 | 0.6023 |

## Summary by method

| model | split_method | n_split_seeds | rmse_mean | mae_mean | r2_mean | spearman_mean | rmse_sd | mae_sd | r2_sd | spearman_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main_full | group_random | 3 | 0.7719 | 0.5709 | 0.6664 | 0.8188 | 0.0369 | 0.0236 | 0.0534 | 0.0204 |
| main_full | scaffold | 3 | 0.8801 | 0.6946 | 0.6063 | 0.7448 | 0.1521 | 0.1219 | 0.2365 | 0.1244 |

## Group-random minus scaffold

| split_seed | rmse_scaffold | mae_scaffold | r2_scaffold | spearman_scaffold | rmse_group_random | mae_group_random | r2_group_random | spearman_group_random | group_random_minus_scaffold_rmse | group_random_minus_scaffold_mae | group_random_minus_scaffold_r2 | group_random_minus_scaffold_spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.7582 | 0.5856 | 0.7526 | 0.8319 | 0.7885 | 0.5936 | 0.6862 | 0.8347 | 0.0303 | 0.0080 | -0.0664 | 0.0028 |
| 123 | 0.8317 | 0.6719 | 0.7327 | 0.8003 | 0.7296 | 0.5464 | 0.7071 | 0.8259 | -0.1020 | -0.1255 | -0.0256 | 0.0257 |
| 2024 | 1.0505 | 0.8262 | 0.3335 | 0.6023 | 0.7977 | 0.5726 | 0.6059 | 0.7958 | -0.2528 | -0.2536 | 0.2724 | 0.1935 |

## Interpretation

Across the three split seeds, compound-grouped random splitting produced lower mean error and more stable results than scaffold splitting. Its mean test RMSE was 0.7719 versus 0.8801 for scaffold splitting, and its RMSE standard deviation was 0.0369 versus 0.1521. The corresponding mean Spearman correlations were 0.8188 and 0.7448.

The scaffold result was sensitive to the selected held-out chemical frameworks. Scaffold seeds 42 and 123 performed well, whereas seed 2024 was substantially harder (RMSE 1.0505, R² 0.3335 and Spearman 0.6023). This is meaningful split sensitivity rather than optimization-seed variation because the training seed was fixed at 42 in every run.

Group-random seed 42 was slightly worse than scaffold seed 42 on RMSE, MAE and R², so a conclusion based only on that pair would be misleading. After averaging all three split seeds, group-random had 0.1082 lower RMSE, 0.1237 lower MAE, 0.0601 higher R² and 0.0740 higher Spearman correlation. The group-random estimates are therefore more repeatable, but the scaffold estimates are the more stringent evidence of generalization to unseen chemical frameworks.

For reporting, use the three-seed mean ± sample standard deviation and present the two splitting methods separately. The scaffold result should be treated as the principal chemical-generalization result, with group-random as a complementary estimate. Three split seeds establish the observed trend, although additional split seeds would narrow the uncertainty around both means.
