# Multi-seed EGFR-MAPGNN ablation analysis

## Design

The analysis compares four architectures across training seeds 42, 123 and 2024. All runs use the same 126-record scaffold test set, so the seeds quantify optimization variability rather than data-split variability. Positive error deltas mean that an ablated model is worse than the full model.

## Mean performance across seeds

| variant | rmse_mean | rmse_sd | mae_mean | mae_sd | r2_mean | r2_sd | spearman_mean | spearman_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 0.8369 | 0.0883 | 0.6394 | 0.0564 | 0.6964 | 0.0645 | 0.8025 | 0.0469 |
| no_graph | 0.9301 | 0.0319 | 0.7295 | 0.0197 | 0.6275 | 0.0253 | 0.7513 | 0.0227 |
| no_pharmacophore | 0.7592 | 0.0403 | 0.5974 | 0.0223 | 0.7515 | 0.0259 | 0.8272 | 0.0117 |
| no_mutation | 0.8182 | 0.0122 | 0.6387 | 0.0264 | 0.7119 | 0.0085 | 0.7959 | 0.0157 |

## Paired seed-level changes from the full model

| training_seed | variant | delta_rmse_vs_full | delta_mae_vs_full | delta_r2_vs_full | delta_spearman_vs_full |
| --- | --- | --- | --- | --- | --- |
| 42 | no_graph | 0.1879 | 0.1565 | -0.1378 | -0.0852 |
| 123 | no_graph | 0.0731 | 0.0722 | -0.0539 | -0.0512 |
| 2024 | no_graph | 0.0185 | 0.0416 | -0.0150 | -0.0172 |
| 42 | no_pharmacophore | -0.0455 | -0.0130 | 0.0288 | 0.0082 |
| 123 | no_pharmacophore | -0.0366 | -0.0185 | 0.0253 | -0.0096 |
| 2024 | no_pharmacophore | -0.1511 | -0.0947 | 0.1114 | 0.0755 |
| 42 | no_mutation | 0.0465 | 0.0272 | -0.0313 | -0.0182 |
| 123 | no_mutation | 0.0081 | 0.0310 | -0.0058 | -0.0376 |
| 2024 | no_mutation | -0.1109 | -0.0603 | 0.0837 | 0.0360 |

## Three-seed ensemble performance

Predictions were averaged across the three training seeds for each architecture before calculating the metrics.

| variant | rmse | mae | r2 | spearman | delta_rmse_vs_full | delta_mae_vs_full |
| --- | --- | --- | --- | --- | --- | --- |
| full | 0.7965 | 0.6137 | 0.7270 | 0.8085 | 0.0000 | 0.0000 |
| no_graph | 0.9083 | 0.7172 | 0.6450 | 0.7572 | 0.1118 | 0.1034 |
| no_pharmacophore | 0.7102 | 0.5581 | 0.7829 | 0.8544 | -0.0862 | -0.0556 |
| no_mutation | 0.8014 | 0.6205 | 0.7237 | 0.8021 | 0.0049 | 0.0068 |

## Compound-clustered bootstrap for ensemble differences

Intervals were obtained by resampling unique compounds, preserving all mutation-context records for a sampled compound. This accounts for repeated contexts of the same molecule. The probability column is the fraction of bootstrap samples in which the ablated model had a larger error than the full model.

| variant | delta_rmse_low | delta_rmse_high | prob_delta_rmse_gt_0 | delta_mae_low | delta_mae_high | prob_delta_mae_gt_0 |
| --- | --- | --- | --- | --- | --- | --- |
| no_graph | 0.0443 | 0.1857 | 0.9996 | 0.0462 | 0.1660 | 0.9999 |
| no_pharmacophore | -0.1657 | -0.0044 | 0.0195 | -0.1184 | 0.0052 | 0.0370 |
| no_mutation | -0.0572 | 0.0719 | 0.5638 | -0.0524 | 0.0699 | 0.5843 |

## Prediction stability across training seeds

| variant | mean_record_prediction_sd | median_record_prediction_sd | p90_record_prediction_sd |
| --- | --- | --- | --- |
| full | 0.2736 | 0.2152 | 0.5434 |
| no_graph | 0.1884 | 0.1289 | 0.4216 |
| no_pharmacophore | 0.2628 | 0.2332 | 0.5719 |
| no_mutation | 0.1689 | 0.1597 | 0.3385 |

## Interpretation

- **Graph branch:** Removing the graph increased RMSE and MAE in all three matched seeds. The graph is the only branch with a directionally consistent benefit for the full model.
- **Pharmacophore branch:** Removing the pharmacophore branch improved RMSE and MAE in all three seeds. Under the present descriptor, fusion architecture and training procedure, the 3D branch is detrimental rather than beneficial.
- **Mutation branch:** Removing mutation inputs worsened error for seeds 42 and 123 but improved it for seed 2024. Its average contribution is small and seed-sensitive, so these experiments do not establish a robust overall benefit.
- **Model selection:** The no-pharmacophore architecture has the best mean RMSE, MAE, R2 and Spearman correlation and is more stable than the full model. It is the evidence-supported primary architecture among those tested.
- **Scope:** Only three optimization seeds and one fixed scaffold partition were evaluated. The compound-clustered bootstrap measures test-set sampling uncertainty, while the seed summary measures limited optimization variability; neither substitutes for additional independent scaffold splits.

## Manuscript implication

The current title and any claim that 3D pharmacophore fusion improves C797S potency prediction are not supported by this ablation. A defensible paper can present the pharmacophore branch as a tested hypothesis with a negative result, or redefine the final model as the graph-plus-mutation architecture and revise the title accordingly.