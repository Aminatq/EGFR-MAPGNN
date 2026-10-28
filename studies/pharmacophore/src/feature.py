#!/usr/bin/env python3
"""
Feature construction for EGFR mutation-conditioned GNN model.

Outputs per molecule/context row:
- 27D atom/node features
- 12D explicit bond/edge features
- 39D EGFR-focused 3D pharmacophore descriptor
- 6D mutation-context vector
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.rdchem import BondType, HybridizationType, BondStereo
from rdkit import RDLogger
from torch_geometric.data import Data
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# -----------------------------
# Fixed dimensions
# -----------------------------
NODE_DIM = 27
EDGE_DIM = 12
PHARM_RAW_DIM = 13
PHARM_DIM = 39
MUT_DIM = 6

# -----------------------------
# Mutation-vector columns/order
# -----------------------------
MUTATION_COLS = [
    "mut_baseline",
    "mut_l858r",
    "mut_t790m",
    "mut_c797s",
    "mut_exon19del",
    "mut_other",
]

# -----------------------------
# 2D graph feature definitions
# -----------------------------
ATOM_TYPES = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Other"]
HYBRIDIZATIONS = [
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP3,
    HybridizationType.SP3D,
    HybridizationType.SP3D2,
    "Other",
]
BOND_TYPES = [BondType.SINGLE, BondType.DOUBLE, BondType.TRIPLE, BondType.AROMATIC]
BOND_STEREO_TYPES = [
    BondStereo.STEREONONE,
    BondStereo.STEREOANY,
    BondStereo.STEREOZ,
    BondStereo.STEREOE,
    BondStereo.STEREOCIS,
    BondStereo.STEREOTRANS,
]

# -----------------------------
# EGFR-focused pharmacophore families
# ZnBinder removed because EGFR is not a zinc metalloprotein target.
# -----------------------------
PHARM_FAMILIES = [
    "Donor",
    "Acceptor",
    "NegIonizable",
    "PosIonizable",
    "Aromatic",
    "Hydrophobe",
    "LumpedHydrophobe",
]


def one_hot(value, choices: List) -> List[float]:
    """Return one-hot vector over choices; unmatched values go to 'Other' when present."""
    if value in choices:
        return [float(value == choice) for choice in choices]
    if "Other" in choices:
        return [float(choice == "Other") for choice in choices]
    return [0.0 for _ in choices]


def degree_one_hot(degree: int) -> List[float]:
    """6D degree encoding: 0,1,2,3,4,>=5."""
    degree = int(degree)
    return [
        float(degree == 0),
        float(degree == 1),
        float(degree == 2),
        float(degree == 3),
        float(degree == 4),
        float(degree >= 5),
    ]


def atom_features(atom: Chem.Atom) -> torch.Tensor:
    """
    27D atom/node vector:
    - Atom type one-hot: 11D
    - Degree one-hot: 6D
    - Hybridization one-hot: 6D
    - Formal charge: 1D
    - Aromaticity: 1D
    - Ring membership: 1D
    - Total H count: 1D
    """
    symbol = atom.GetSymbol()
    atom_type = symbol if symbol in ATOM_TYPES[:-1] else "Other"

    feats = []
    feats += one_hot(atom_type, ATOM_TYPES)                                  # 11D
    feats += degree_one_hot(atom.GetTotalDegree())                           # 6D
    feats += one_hot(atom.GetHybridization(), HYBRIDIZATIONS)                # 6D
    feats += [float(atom.GetFormalCharge())]                                 # 1D
    feats += [float(atom.GetIsAromatic())]                                   # 1D
    feats += [float(atom.IsInRing())]                                        # 1D
    feats += [float(atom.GetTotalNumHs())]                                   # 1D

    if len(feats) != NODE_DIM:
        raise ValueError(f"Atom feature length {len(feats)} != {NODE_DIM}")

    return torch.tensor(feats, dtype=torch.float32)


def bond_features(bond: Chem.Bond) -> torch.Tensor:
    """
    12D bond/edge vector:
    - Bond type one-hot: 4D
    - Conjugation: 1D
    - Ring membership: 1D
    - Bond stereo one-hot: 6D
    """
    feats = []
    feats += one_hot(bond.GetBondType(), BOND_TYPES)                         # 4D
    feats += [float(bond.GetIsConjugated())]                                 # 1D
    feats += [float(bond.IsInRing())]                                        # 1D
    feats += one_hot(bond.GetStereo(), BOND_STEREO_TYPES)                    # 6D

    if len(feats) != EDGE_DIM:
        raise ValueError(f"Bond feature length {len(feats)} != {EDGE_DIM}")

    return torch.tensor(feats, dtype=torch.float32)


def mol_to_graph(smiles: str) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Convert SMILES to x, edge_index, edge_attr."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    x = torch.stack([atom_features(atom) for atom in mol.GetAtoms()])

    edge_index = []
    edge_attr = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = bond_features(bond)

        # Bidirectional edges with identical bond attributes
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bf)
        edge_attr.append(bf)

    if len(edge_index) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.stack(edge_attr).to(torch.float32)

    return x, edge_index, edge_attr


class EGFRPharmacophoreExtractor:
    """
    EGFR-focused pharmacophore extractor.

    For each detected pharmacophore region:
    - 7D family one-hot without ZnBinder
    - Average Gasteiger charge
    - Total molar refractivity
    - Average LogP contribution
    - Local TPSA
    - Distance from pharmacophore center to molecular centroid
    - Pharmacophore region radius

    Raw feature dimension = 13D.
    Molecular descriptor = max + mean + sum pooling = 39D.
    """

    def __init__(self):
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        self.factory = AllChem.BuildFeatureFactory(fdef)

    @staticmethod
    def load_sdf(sdf_path: str) -> Optional[Chem.Mol]:
        if not os.path.exists(sdf_path) or os.path.getsize(sdf_path) == 0:
            return None
        try:
            suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
            mol = suppl[0] if len(suppl) else None
            if mol is None or mol.GetNumConformers() == 0:
                return None
            AllChem.ComputeGasteigerCharges(mol)
            return mol
        except Exception:
            return None

    @staticmethod
    def _safe_gasteiger_charge(atom: Chem.Atom) -> float:
        try:
            value = atom.GetDoubleProp("_GasteigerCharge")
            if np.isnan(value) or np.isinf(value):
                return 0.0
            return float(value)
        except Exception:
            return 0.0

    @staticmethod
    def _atom_coordinates(mol: Chem.Mol, atom_ids: List[int]) -> np.ndarray:
        conf = mol.GetConformer()
        coords = []
        for atom_id in atom_ids:
            pos = conf.GetAtomPosition(int(atom_id))
            coords.append([pos.x, pos.y, pos.z])
        return np.asarray(coords, dtype=np.float32)

    def extract(self, mol3d: Chem.Mol) -> np.ndarray:
        try:
            feats = self.factory.GetFeaturesForMol(mol3d)
        except Exception:
            return np.zeros(PHARM_DIM, dtype=np.float32)

        try:
            crippen = rdMolDescriptors._CalcCrippenContribs(mol3d)
        except Exception:
            crippen = [(0.0, 0.0)] * mol3d.GetNumAtoms()

        try:
            tpsa = rdMolDescriptors._CalcTPSAContribs(mol3d)
        except Exception:
            tpsa = [0.0] * mol3d.GetNumAtoms()

        # Molecular centroid from all atom coordinates, including explicit hydrogens in SDF.
        all_atom_ids = list(range(mol3d.GetNumAtoms()))
        all_coords = self._atom_coordinates(mol3d, all_atom_ids)
        mol_centroid = all_coords.mean(axis=0)

        region_vectors = []

        for feat in feats:
            family = feat.GetFamily()
            if family not in PHARM_FAMILIES:
                continue

            atom_ids = list(feat.GetAtomIds())
            if not atom_ids:
                continue

            try:
                coords = self._atom_coordinates(mol3d, atom_ids)
                center = coords.mean(axis=0)

                family_onehot = one_hot(family, PHARM_FAMILIES)              # 7D

                charges = []
                logp_values = []
                mr_values = []
                local_tpsa = 0.0

                for atom_id in atom_ids:
                    atom = mol3d.GetAtomWithIdx(int(atom_id))
                    charges.append(self._safe_gasteiger_charge(atom))
                    logp_values.append(float(crippen[atom_id][0]))
                    mr_values.append(float(crippen[atom_id][1]))
                    local_tpsa += float(tpsa[atom_id])

                avg_charge = float(np.mean(charges)) if charges else 0.0
                total_mr = float(np.sum(mr_values)) if mr_values else 0.0
                avg_logp = float(np.mean(logp_values)) if logp_values else 0.0
                distance_to_centroid = float(np.linalg.norm(center - mol_centroid))

                if len(coords) > 1:
                    region_radius = float(np.mean(np.linalg.norm(coords - center, axis=1)))
                else:
                    region_radius = 0.0

                raw = (
                    family_onehot
                    + [
                        avg_charge,
                        total_mr,
                        avg_logp,
                        float(local_tpsa),
                        distance_to_centroid,
                        region_radius,
                    ]
                )

                if len(raw) != PHARM_RAW_DIM:
                    raise ValueError(f"Pharmacophore raw feature length {len(raw)} != {PHARM_RAW_DIM}")

                region_vectors.append(raw)

            except Exception:
                continue

        if not region_vectors:
            return np.zeros(PHARM_DIM, dtype=np.float32)

        arr = np.asarray(region_vectors, dtype=np.float32)

        max_pool = np.max(arr, axis=0)
        mean_pool = np.mean(arr, axis=0)
        sum_pool = np.sum(arr, axis=0)

        out = np.concatenate([max_pool, mean_pool, sum_pool], axis=0).astype(np.float32)

        if out.shape[0] != PHARM_DIM:
            raise ValueError(f"Pharmacophore feature length {out.shape[0]} != {PHARM_DIM}")

        return out


def row_to_data(row: pd.Series, sdf_dir: str, pharma_extractor: EGFRPharmacophoreExtractor) -> Optional[Data]:
    """Build one PyTorch Geometric Data object from one context row."""
    graph = mol_to_graph(row["smiles"])
    if graph is None:
        return None

    x, edge_index, edge_attr = graph

    sdf_path = os.path.join(sdf_dir, str(row["sdf_file"]))
    mol3d = pharma_extractor.load_sdf(sdf_path)
    if mol3d is None:
        return None

    ph = pharma_extractor.extract(mol3d)

    mut = row[MUTATION_COLS].astype(float).to_numpy(dtype=np.float32)

    y = float(row["pIC50"])

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        ph3d=torch.tensor(ph, dtype=torch.float32).view(1, PHARM_DIM),
        mut=torch.tensor(mut, dtype=torch.float32).view(1, MUT_DIM),
        y=torch.tensor([y], dtype=torch.float32),
    )

    return data


def build_dataset(
    context_csv: str,
    sdf_dir: str,
    max_rows: Optional[int] = None,
    show_progress: bool = True,
) -> Tuple[List[Data], pd.DataFrame, pd.DataFrame]:
    """
    Build a list of Data objects.

    Returns:
    - data_list
    - kept metadata dataframe
    - skipped report dataframe
    """
    df = pd.read_csv(context_csv)
    if max_rows is not None:
        df = df.head(int(max_rows)).copy()

    missing_cols = [col for col in ["smiles", "sdf_file", "pIC50"] + MUTATION_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {context_csv}: {missing_cols}")

    extractor = EGFRPharmacophoreExtractor()

    data_list = []
    kept_rows = []
    skipped = []

    iterator = df.iterrows()
    if show_progress:
        iterator = tqdm(iterator, total=len(df), desc=f"Build PyG dataset: {os.path.basename(context_csv)}")

    for idx, row in iterator:
        try:
            data = row_to_data(row, sdf_dir=sdf_dir, pharma_extractor=extractor)
            if data is None:
                skipped.append({"row_index": idx, "compound_id": row.get("compound_id", ""), "reason": "feature_build_failed"})
                continue

            data_list.append(data)
            kept_rows.append(row.to_dict())

        except Exception as exc:
            skipped.append({"row_index": idx, "compound_id": row.get("compound_id", ""), "reason": str(exc)})

    kept_df = pd.DataFrame(kept_rows)
    skipped_df = pd.DataFrame(skipped)

    return data_list, kept_df, skipped_df


if __name__ == "__main__":
    print("This module defines feature builders. Use it through training or test scripts.")
    print(f"NODE_DIM={NODE_DIM}, EDGE_DIM={EDGE_DIM}, PHARM_DIM={PHARM_DIM}, MUT_DIM={MUT_DIM}")
