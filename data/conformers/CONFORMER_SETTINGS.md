# Conformer-generation settings

Precomputed SDF files are not distributed in this repository. The script `steps/02_conformer_generation/generate_mmff94_conformers.py` generates one SDF file per compound using the following documented procedure:

| Setting | Value |
| --- | --- |
| Input | Canonical isomeric SMILES in the supplied compound manifest |
| Explicit hydrogens | Added before 3D embedding |
| Embedding method | RDKit ETKDGv3 |
| Number of attempted conformers | 20 per compound |
| Embedding seed | 42 by default; configurable with `--seed` |
| RMS pruning threshold | 0.10 Å |
| Chirality | Enforced during embedding |
| Force field | MMFF94 |
| Optimization limit | 500 iterations per conformer |
| Exported geometry | Lowest-energy converged MMFF94 conformer |

The historical SDF archive used in the original analyses contained lowest-energy MMFF94 conformers but did not preserve the complete embedding parameter record. The public script supplies an explicit, reproducible RDKit procedure for regeneration. It should not be interpreted as evidence that regenerated coordinates are bitwise identical to the historical SDF files.

Generate general EGFR conformers:

```bash
python steps/02_conformer_generation/generate_mmff94_conformers.py --manifest data/processed/general_compound_manifest.csv --output_dir data/sdf/general
```

Generate C797S conformers:

```bash
python steps/02_conformer_generation/generate_mmff94_conformers.py --manifest data/processed/c797s_compound_manifest.csv --output_dir data/sdf/c797s
```
