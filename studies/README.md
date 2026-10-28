# Reported supplementary studies

These directories contain code used for analyses reported in the manuscript and Supplementary Information:

- `data_split_sensitivity/`: full-model performance across group-random and scaffold partitions;
- `ablation/`: independent removal of graph, pharmacophore, and mutation branches;
- `pharmacophore/`: feature-standardization, dimensionality, and gating experiments;
- `benchmarks/`: ECFP4 random forest, ECFP4 support-vector regression, and matched direct C797S neural training; and
- `initialization_seed/`: fixed-partition variability across neural-network training seeds.

Each study reuses the curated data, split files, and regenerated conformers supplied at the repository root. Large intermediates, checkpoints, logs, and historical server-specific workflow documents are excluded.
