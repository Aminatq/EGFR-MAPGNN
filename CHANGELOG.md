# Changelog

## v1.0.0

- Initial public reproducibility release for EGFR-MAPGNN.
- Includes curated IC50 modelling tables, exact group-random and scaffold-disjoint split definitions, model and workflow code, configuration files, and compact manuscript-supporting results.
- Includes reproducible RDKit ETKDGv3/MMFF94 conformer-generation code and settings; precomputed SDF conformers are intentionally excluded.
- Includes completed random-forest, SVR, LightGBM, and matched direct C797S-only training benchmark summaries.
- Excludes trained checkpoints, feature caches, per-epoch logs, and large per-record prediction files to keep the repository compact; a compact three-seed ensemble prediction table is retained for bootstrap reproducibility.

