# EGFR-MAPGNN split-sensitivity ablation analysis

Training seed 42 was fixed throughout. The analysis compares the full model and three independently trained leave-one-branch-out architectures across scaffold and compound-grouped random splits generated with seeds 42, 123, and 2024.

## Mean test performance

| Split method | Architecture | RMSE | MAE | R² | Spearman |
| --- | --- | ---: | ---: | ---: | ---: |
| Scaffold | Full | 0.8801 ± 0.1521 | 0.6946 ± 0.1219 | 0.6063 ± 0.2365 | 0.7448 ± 0.1244 |
| Scaffold | No graph | 0.9587 ± 0.0488 | 0.7559 ± 0.0434 | 0.5567 ± 0.1553 | 0.7552 ± 0.0693 |
| Scaffold | **No pharmacophore** | **0.8193 ± 0.1236** | **0.6710 ± 0.1011** | **0.6631 ± 0.1854** | **0.7996 ± 0.0590** |
| Scaffold | No mutation | 0.8545 ± 0.0724 | 0.6845 ± 0.0848 | 0.6433 ± 0.1511 | 0.7846 ± 0.0599 |
| Group-random | **Full** | **0.7719 ± 0.0369** | **0.5709 ± 0.0236** | **0.6664 ± 0.0534** | **0.8188 ± 0.0204** |
| Group-random | No graph | 0.9214 ± 0.0559 | 0.6949 ± 0.0504 | 0.5249 ± 0.0747 | 0.6985 ± 0.0670 |
| Group-random | No pharmacophore | 0.8312 ± 0.0227 | 0.6214 ± 0.0283 | 0.6151 ± 0.0309 | 0.7470 ± 0.0142 |
| Group-random | No mutation | 0.8400 ± 0.0234 | 0.6360 ± 0.0195 | 0.6068 ± 0.0331 | 0.7518 ± 0.0505 |

## Branch conclusions

**Graph branch.** Removing the graph increased mean RMSE by 0.0786 on scaffold splits and 0.1494 on group-random splits. The graph is the dominant representation, although scaffold seed 2024 was an exception in which all three ablations surpassed the full model.

**Pharmacophore branch.** On scaffold splits, removing pharmacophore features improved every metric in every split seed: mean RMSE decreased by 0.0608 and mean Spearman increased by 0.0548. On group-random splits, removing the branch worsened every metric in every split seed: mean RMSE increased by 0.0593 and mean Spearman decreased by 0.0718. Pharmacophore fusion therefore helps interpolation among related chemical series but does not improve extrapolation to unseen scaffolds under the current representation and fusion design.

**Mutation branch.** Removing mutation features improved the scaffold mean, driven mainly by the difficult seed-2024 partition, but worsened every group-random run. The mutation signal is useful when related chemistry is represented in training, while its scaffold-generalization benefit is not consistent.

## Model and title decision

For the strict scaffold-generalization objective, the graph-plus-mutation architecture is the best-supported final architecture. For group-random interpolation, the full graph-plus-pharmacophore-plus-mutation model is clearly best. Averaged equally across all six partitions, full and no-pharmacophore RMSE are nearly identical (approximately 0.8260 and 0.8253), while the full model has better overall rank correlation.

The data support reporting the full EGFR-MAPGNN as a multimodal model only if the paper explicitly states that the value of pharmacophore fusion is split-dependent. A title that implies uniform improvement from 3D fusion is not supported. The most accurate pharmacophore-focused framing is to describe the study as an evaluation of 3D pharmacophore fusion and report its benefit for group-random interpolation together with its failure to improve scaffold extrapolation.
