#!/usr/bin/env python3
"""Branch-configurable EGFR-MAPGNN used only for the ablation study."""

from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

from src.feature import EDGE_DIM, MUT_DIM, NODE_DIM, PHARM_DIM


VARIANT_FLAGS = {
    "full": {"use_graph": True, "use_pharm": True, "use_mut": True},
    "no_graph": {"use_graph": False, "use_pharm": True, "use_mut": True},
    "no_pharmacophore": {"use_graph": True, "use_pharm": False, "use_mut": True},
    "no_mutation": {"use_graph": True, "use_pharm": True, "use_mut": False},
}


def flags_for_variant(variant: str) -> dict:
    """Return branch flags for a named, prespecified experiment."""
    if variant not in VARIANT_FLAGS:
        allowed = ", ".join(VARIANT_FLAGS)
        raise ValueError(f"Unknown variant '{variant}'. Choose one of: {allowed}")
    return dict(VARIANT_FLAGS[variant])


class EGFRMutationGATv2Regressor(nn.Module):
    """MAPGNN regressor with independently removable information branches."""

    def __init__(
        self,
        hidden_dim: int = 128,
        pharma_hidden: int = 256,
        mut_hidden: int = 32,
        dropout: float = 0.30,
        heads=(8, 8, 4, 4, 2),
        use_graph: bool = True,
        use_pharm: bool = True,
        use_mut: bool = True,
    ):
        super().__init__()
        if not any((use_graph, use_pharm, use_mut)):
            raise ValueError("At least one model branch must be enabled.")

        self.hidden_dim = int(hidden_dim)
        self.pharma_hidden = int(pharma_hidden)
        self.mut_hidden = int(mut_hidden)
        self.dropout = float(dropout)
        self.use_graph = bool(use_graph)
        self.use_pharm = bool(use_pharm)
        self.use_mut = bool(use_mut)
        self.heads = tuple(heads)

        if self.use_graph:
            self.node_encoder = nn.Sequential(
                nn.Linear(NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout * 0.5)
            )
            self.edge_encoder = nn.Sequential(
                nn.Linear(EDGE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU()
            )
            self.gnn_layers = nn.ModuleList([
                GATv2Conv(
                    in_channels=hidden_dim, out_channels=hidden_dim, heads=h,
                    concat=False, edge_dim=hidden_dim, dropout=dropout,
                )
                for h in self.heads
            ])
            self.gnn_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in self.heads])

        if self.use_pharm:
            self.pharma_encoder = nn.Sequential(
                nn.Linear(PHARM_DIM, pharma_hidden), nn.LayerNorm(pharma_hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(pharma_hidden, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            )

        if self.use_mut:
            self.mutation_encoder = nn.Sequential(
                nn.Linear(MUT_DIM, mut_hidden), nn.LayerNorm(mut_hidden), nn.ReLU(), nn.Dropout(dropout * 0.5),
                nn.Linear(mut_hidden, mut_hidden), nn.LayerNorm(mut_hidden), nn.ReLU(),
            )

        fusion_dim = 0
        if self.use_graph:
            fusion_dim += hidden_dim
        if self.use_pharm:
            fusion_dim += hidden_dim
        if self.use_mut:
            fusion_dim += mut_hidden
        self.fusion_dim = fusion_dim

        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

    def graph_embedding(self, data) -> torch.Tensor:
        if not self.use_graph:
            raise RuntimeError("The graph branch is disabled for this variant.")
        x = self.node_encoder(data.x)
        edge_attr = self.edge_encoder(data.edge_attr)
        for conv, norm in zip(self.gnn_layers, self.gnn_norms):
            x = norm(x + conv(x, data.edge_index, edge_attr))
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        batch = data.batch if hasattr(data, "batch") and data.batch is not None else torch.zeros(
            x.size(0), dtype=torch.long, device=x.device
        )
        return global_mean_pool(x, batch)

    @staticmethod
    def _reshape_mol_tensor(t: torch.Tensor, batch_size: int, dim: int) -> torch.Tensor:
        return t.view(batch_size, dim)

    def encode(self, data, return_parts: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size = int(getattr(data, "num_graphs", 1))
        pieces = []
        out = {}
        if self.use_graph:
            graph = self.graph_embedding(data)
            batch_size = graph.size(0)
            pieces.append(graph)
            out["graph"] = graph
        if self.use_pharm:
            pharm = self.pharma_encoder(self._reshape_mol_tensor(data.ph3d, batch_size, PHARM_DIM))
            pieces.append(pharm)
            out["pharm"] = pharm
        if self.use_mut:
            mutation = self.mutation_encoder(self._reshape_mol_tensor(data.mut, batch_size, MUT_DIM))
            pieces.append(mutation)
            out["mutation"] = mutation
        fused = torch.cat(pieces, dim=1)
        out["fused"] = fused
        return out if return_parts else fused

    def forward(self, data) -> torch.Tensor:
        return self.regressor(self.encode(data)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

