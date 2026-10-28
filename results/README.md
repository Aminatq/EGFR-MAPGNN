# Results included in this release

This directory contains compact result tables that support the manuscript. The tables are included for transparency and checking reported values; they are not substitutes for rerunning the analysis.

| Directory | Contents |
| --- | --- |
| `main_model/` | Full EGFR-MAPGNN summaries for group-random and scaffold-disjoint split sensitivity |
| `ablations/` | Multi-seed branch-ablation and split-sensitivity tables |
| `benchmarks/` | Multi-seed comparison of EGFR-MAPGNN, direct C797S training, and ECFP4-plus-mutation random forest, SVR, and LightGBM baselines |
| `pharmacophore/` | Pharmacophore-control experiment summaries |
| `initialization_seed_study/` | Fixed group-random seed-42 partition results across neural-network training seeds |

Large checkpoints, per-epoch logs, feature caches, and large per-record prediction files are excluded from the public release because they are not required to inspect the reported summary results and would substantially increase repository size. The compact three-seed ensemble prediction table required for the initialization-seed bootstrap analysis is retained.

