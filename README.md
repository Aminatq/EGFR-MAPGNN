# EGFR-MAPGNN

EGFR-MAPGNN is a mutation-aware multimodal graph neural network for predicting the pIC50 of EGFR inhibitors, with a focus on C797S-containing mutation contexts. The final prediction is produced by a neural regression head; this release contains no XGBoost component.

## What this release contains

- curated ChEMBL-derived IC50 modelling data and processed ligand-context tables;
- exact compound-group random and Bemis–Murcko scaffold split definitions for seeds 42, 123, and 2024;
- data preparation, feature extraction, splitting, pretraining, fine-tuning, evaluation, and prediction code;
- a documented RDKit ETKDGv3/MMFF94 conformer-generation workflow;
- Conda and pip environment specifications; and
- compact result tables supporting the reported full-model, ablation, pharmacophore, baseline, and initialization-seed analyses.

Precomputed SDF conformers and trained checkpoint files are deliberately excluded. The conformer-generation script creates one lowest-energy MMFF94 conformer per molecule from the included compound manifests.

## Installation

Create the reported Python 3.9 Conda environment:

```bash
conda env create -f environment.yml
conda activate egfr-mapgnn
```

Alternatively, install the pip packages listed in `requirements.txt` into an existing compatible environment.

## Software environment

The reported `egfr_v2` training environment used Python 3.9. The included environment and requirements files record the public workflow dependencies, including scikit-learn and LightGBM for the completed conventional-baseline analyses.

## Reproducible workflow

Run commands from the repository root. The commands below are intentionally separate.

1. Create the curated ligand-context tables from the supplied ChEMBL-derived source table:

```bash
python steps/01_data_preparation/prepare_data.py --input data/raw/3_EGFR_categorized_complete.csv --outdir data/processed
```

2. Regenerate the conformers. Full parameters are documented in `data/conformers/CONFORMER_SETTINGS.md`.

```bash
python steps/02_conformer_generation/generate_mmff94_conformers.py --manifest data/processed/general_compound_manifest.csv --output_dir data/sdf/general
```

```bash
python steps/02_conformer_generation/generate_mmff94_conformers.py --manifest data/processed/c797s_compound_manifest.csv --output_dir data/sdf/c797s
```

3. The exact manuscript split files are already included in `data/splits/`. To generate a new split, use:

```bash
python steps/04_splitting/make_splits.py --general_context data/processed/general_egfr_context.csv --c797s_context data/processed/c797s_context.csv --outdir data/splits_generated --seed 42
```

4. Build feature caches, pretrain on the general EGFR data, fine-tune on C797S data, and evaluate using the scripts in `steps/03_feature_extraction/` through `steps/07_evaluation/`. Training settings are in `config/model_config.yaml`.

## Data and split conventions

The Stage 1 dataset contains general EGFR IC50 records after ligand-level exclusion of molecules ever associated with a C797S-containing assay. The Stage 2 dataset contains C797S-containing IC50 records. Activity labels are ChEMBL pChEMBL values for IC50 records and are treated as pIC50 values. Replicate ligand–mutation-context measurements are aggregated with the median pIC50.

The mutation vector has six elements in this order: baseline or unspecified EGFR, L858R, T790M, C797S, exon 19 deletion, and other mutation. Multiple mutation indicators can be active for a record.

The split files are group-aware: a compound cannot occur in more than one partition. Scaffold splits use Bemis–Murcko scaffolds and keep each scaffold group in one partition.

## Results supplied with the release

The `results/` directory provides compact, manuscript-supporting tables only. It does not contain checkpoints, per-epoch logs, or large prediction files. See `results/README.md` for the provenance of each table.

## Data provenance and use

The source bioactivity data were retrieved from ChEMBL release 36, accessed 19 February 2026, for human EGFR target CHEMBL203. Users must comply with the terms governing ChEMBL data and cite the relevant ChEMBL publication when using these data. See `data/DATA_NOTICE.md`.

## Citation

Please cite the associated manuscript and this GitHub release. The citation file includes the manuscript author list and title. Replace only the clearly marked GitHub username after creating the repository.

## Repository

The public reproducibility repository is available at https://github.com/Aminatq/EGFR-MAPGNN.

## License

The source code is distributed under the MIT License. The included curated data remain subject to the source-data terms described in `data/DATA_NOTICE.md`.


