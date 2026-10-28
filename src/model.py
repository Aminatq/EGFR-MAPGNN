#!/usr/bin/env python3
"""
Deep EGFR mutation-conditioned GATv2 regression model.

Inputs per PyG batch:
- data.x:          [total_nodes, 27]
- data.edge_index: [2, total_edges]
- data.edge_attr:  [total_edges, 12]
- data.ph3d:       [batch_size, 39]
- data.mut:        [batch_size, 6]

Output:
- predicted pIC50: [batch_size]
"""

from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

from src.feature import NODE_DIM, EDGE_DIM, PHARM_DIM, MUT_DIM


class EGFRMutationGATv2Regressor(nn.Module):
    """
    Mutation-conditioned 2D/3D GATv2 regression model.

    Main model:
    - Graph branch: 27D nodes + 12D edges -> 128D graph embedding
    - Pharmacophore branch: 39D -> 256 -> 128D pharmacophore embedding
    - Mutation branch: 6D -> 32 -> 32D mutation embedding
    - Fusion: 128 + 128 + 32 = 288D
    - Head: 288 -> 512 -> 256 -> 128 -> 1

    Ablations can be run with use_pharm=False and/or use_mut=False.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        pharma_hidden: int = 256,
        mut_hidden: int = 32,
        dropout: float = 0.30,
        heads=(8, 8, 4, 4, 2),
        use_pharm: bool = True,
        use_mut: bool = True,
    ):
        super().__init__()

        self.hidden_dim = int(hidden_dim)
        self.pharma_hidden = int(pharma_hidden)
        self.mut_hidden = int(mut_hidden)
        self.dropout = float(dropout)
        self.use_pharm = bool(use_pharm)
        self.use_mut = bool(use_mut)
        self.heads = tuple(heads)

        # -----------------------------
        # Node and edge encoders
        # -----------------------------
        self.node_encoder = nn.Sequential(
            nn.Linear(NODE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(EDGE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # -----------------------------
        # Edge-aware GATv2 stack
        # concat=False keeps output dimension = hidden_dim for every layer.
        # -----------------------------
        self.gnn_layers = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                heads=h,
                concat=False,
                edge_dim=hidden_dim,
                dropout=dropout,
            )
            for h in self.heads
        ])

        self.gnn_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in self.heads
        ])

        # -----------------------------
        # 3D pharmacophore encoder
        # -----------------------------
        self.pharma_encoder = nn.Sequential(
            nn.Linear(PHARM_DIM, pharma_hidden),
            nn.LayerNorm(pharma_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(pharma_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # -----------------------------
        # 6D mutation-context encoder
        # -----------------------------
        self.mutation_encoder = nn.Sequential(
            nn.Linear(MUT_DIM, mut_hidden),
            nn.LayerNorm(mut_hidden),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Linear(mut_hidden, mut_hidden),
            nn.LayerNorm(mut_hidden),
            nn.ReLU(),
        )

        fusion_dim = hidden_dim
        if self.use_pharm:
            fusion_dim += hidden_dim
        if self.use_mut:
            fusion_dim += mut_hidden

        self.fusion_dim = fusion_dim

        # -----------------------------
        # Deep regression head
        # -----------------------------
        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            nn.Linear(128, 1),
        )

    def graph_embedding(self, data) -> torch.Tensor:
        """Encode molecular graph into a 128D molecular embedding."""
        x = self.node_encoder(data.x)
        edge_attr = self.edge_encoder(data.edge_attr)

        for conv, norm in zip(self.gnn_layers, self.gnn_norms):
            x_res = conv(x, data.edge_index, edge_attr)
            x = x + x_res
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if hasattr(data, "batch") and data.batch is not None:
            batch = data.batch
        else:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        return global_mean_pool(x, batch)

    @staticmethod
    def _reshape_mol_tensor(t: torch.Tensor, batch_size: int, dim: int) -> torch.Tensor:
        """Ensure molecule-level tensors have shape [batch_size, dim]."""
        if t.dim() == 1:
            t = t.view(batch_size, dim)
        elif t.dim() == 2:
            if t.size(0) == batch_size and t.size(1) == dim:
                return t
            t = t.view(batch_size, dim)
        else:
            t = t.view(batch_size, dim)
        return t

    def encode(self, data, return_parts: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Return the fused molecular representation.

        If return_parts=True, returns a dictionary with graph/pharm/mutation/fused embeddings.
        """
        g = self.graph_embedding(data)
        batch_size = g.size(0)

        pieces = [g]
        out = {"graph": g}

        if self.use_pharm:
            ph_in = self._reshape_mol_tensor(data.ph3d, batch_size, PHARM_DIM)
            ph = self.pharma_encoder(ph_in)
            pieces.append(ph)
            out["pharm"] = ph

        if self.use_mut:
            mut_in = self._reshape_mol_tensor(data.mut, batch_size, MUT_DIM)
            mut = self.mutation_encoder(mut_in)
            pieces.append(mut)
            out["mutation"] = mut

        z = torch.cat(pieces, dim=1)
        out["fused"] = z

        if return_parts:
            return out
        return z

    def forward(self, data) -> torch.Tensor:
        z = self.encode(data, return_parts=False)
        y_hat = self.regressor(z).squeeze(-1)
        return y_hat


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = EGFRMutationGATv2Regressor()
    print(model)
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Fusion dimension: {model.fusion_dim}")
