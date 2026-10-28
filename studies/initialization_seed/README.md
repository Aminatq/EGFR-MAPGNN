# Initialization-seed study code

This study quantifies neural-network initialization and optimization variability while holding the group-random seed-42 data partition fixed. The full model was trained with training seeds 42, 123, and 2024.

The compact results are in `results/initialization_seed_study/`. The summary script computes per-seed metrics, mean plus sample standard deviation, the three-seed prediction ensemble, and compound-clustered bootstrap confidence intervals when given the three prediction files.

The historical shell scripts are included as parameter records. Before reusing them, update output paths for the local machine and replace historical source paths with the repository-root paths.
