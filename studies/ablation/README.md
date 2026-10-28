# Ablation study code

This directory contains the source code for the reported EGFR-MAPGNN branch ablations. The four variants are: full model, no graph branch, no pharmacophore branch, and no mutation branch. Each ablated architecture is trained independently; branch removal is not simulated after a full-model run.

The supplied `results/ablations/` directory contains compact multi-seed and split-sensitivity summary tables. The scripts in this directory are retained to permit independent reconstruction of those analyses using the curated data, exact splits, and regenerated conformers from the repository root.

Run commands from the repository root after generating conformers. Any historical server paths, checkpoints, raw prediction files, and workflow helpers have been intentionally excluded from this public release.
