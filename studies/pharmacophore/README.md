# Pharmacophore branch improvement study

This isolated study tests whether the existing 39-dimensional pharmacophore branch can be improved without changing or regenerating conformers.

| Configuration | Standardization | Pharmacophore embedding | Learned gate |
|---|---:|---:|---:|
| Existing full control | no | 128 | no |
| No-pharmacophore control | not applicable | 0 | not applicable |
| `improved_a` | yes | 128 | no |
| `improved_b` | yes | 32 | no |
| `improved_c` | yes | 32 | yes |

The existing controls are read from `../ablation_study/outputs`. New outputs remain under this folder.

## Leakage protection

The pharmacophore mean and standard deviation are fitted only on the Stage-1 general-EGFR training set. They are saved in the Stage-1 checkpoint and reused unchanged for Stage-1 validation, all Stage-2 partitions and final evaluation. Stage 2 never refits the scaler.

## Gate definition

`improved_c` learns one global sigmoid gate for each of the 32 pharmacophore embedding dimensions. Gate logits start at 2, corresponding to an initial multiplier of approximately 0.881. Training can retain or suppress each dimension.

See `docs/workflow.md` for commands that can be run separately.

## Group-random extension

The same five-model comparison can be repeated on the compound-grouped random seed-42 split using `docs/commands_group_random_seed42.md`. It includes newly matched full and no-pharmacophore controls whose Stage-1 and Stage-2 data both use the group-random partition.
