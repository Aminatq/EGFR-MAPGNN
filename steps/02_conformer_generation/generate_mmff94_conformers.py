#!/usr/bin/env python3
"""Generate one lowest-energy MMFF94 conformer per molecule from a manifest CSV.

The input CSV must contain ``smiles`` and ``sdf_file`` columns. Each output SDF
contains explicit hydrogens and a single ETKDGv3-embedded, MMFF94-optimized
conformer. See data/conformers/CONFORMER_SETTINGS.md for the documented method.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def build_lowest_energy_conformer(smiles: str, n_conformers: int, seed: int, max_iterations: int):
    """Return an H-added molecule and its lowest-energy converged conformer ID."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("invalid SMILES")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = 0.10
    params.enforceChirality = True
    params.useSmallRingTorsions = True

    conformer_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=int(n_conformers), params=params))
    if not conformer_ids:
        raise RuntimeError("ETKDGv3 did not generate a conformer")

    optimized = AllChem.MMFFOptimizeMoleculeConfs(
        mol,
        numThreads=0,
        maxIters=int(max_iterations),
        mmffVariant="MMFF94",
    )
    candidates = [
        (conf_id, float(energy))
        for conf_id, (status, energy) in zip(conformer_ids, optimized)
        if int(status) == 0 and math.isfinite(float(energy))
    ]
    if not candidates:
        raise RuntimeError("no conformer converged with MMFF94")
    return mol, min(candidates, key=lambda item: item[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="CSV with smiles and sdf_file columns")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_conformers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_iterations", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    required = {"smiles", "sdf_file"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = []

    for row in manifest.itertuples(index=False):
        sdf_file = Path(str(row.sdf_file)).name
        if not sdf_file.lower().endswith(".sdf"):
            sdf_file = f"{sdf_file}.sdf"
        output_path = output_dir / sdf_file

        if output_path.exists() and not args.overwrite:
            report.append({"sdf_file": sdf_file, "status": "skipped_existing", "mmff94_energy": None})
            continue

        try:
            mol, (conf_id, energy) = build_lowest_energy_conformer(
                row.smiles,
                args.num_conformers,
                args.seed,
                args.max_iterations,
            )
            mol.SetProp("CONFORMER_METHOD", "ETKDGv3; MMFF94; lowest converged energy")
            mol.SetProp("MMFF94_ENERGY", f"{energy:.8f}")
            mol.SetProp("EMBEDDING_SEED", str(args.seed))
            Chem.MolToMolFile(mol, str(output_path), confId=conf_id)
            report.append({"sdf_file": sdf_file, "status": "written", "mmff94_energy": energy})
        except Exception as exc:
            report.append({"sdf_file": sdf_file, "status": f"failed: {exc}", "mmff94_energy": None})

    report_path = output_dir / "conformer_generation_report.csv"
    pd.DataFrame(report).to_csv(report_path, index=False)
    n_written = sum(item["status"] == "written" for item in report)
    n_failed = sum(str(item["status"]).startswith("failed:") for item in report)
    print(f"Wrote {n_written} conformers; {n_failed} failed. Report: {report_path}")


if __name__ == "__main__":
    main()
