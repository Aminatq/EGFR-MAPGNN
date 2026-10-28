#!/usr/bin/env python3
"""EGFR-MAPGNN pharmacophore standardization, capacity, and gate experiments."""

from typing import Dict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

from src.feature import EDGE_DIM, MUT_DIM, NODE_DIM, PHARM_DIM


EXPERIMENTS = {
    "improved_a": {"standardize_pharm": True, "pharm_embedding_dim": 128, "use_pharm_gate": False},
    "improved_b": {"standardize_pharm": True, "pharm_embedding_dim": 32, "use_pharm_gate": False},
    "improved_c": {"standardize_pharm": True, "pharm_embedding_dim": 32, "use_pharm_gate": True},
}


def settings_for_experiment(name: str) -> dict:
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{name}'. Choose one of: {', '.join(EXPERIMENTS)}")
    return dict(EXPERIMENTS[name])


class EGFRPharmacophoreExperimentRegressor(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        mut_hidden: int = 32,
        dropout: float = 0.30,
        heads=(8, 8, 4, 4, 2),
        pharm_embedding_dim: int = 128,
        use_pharm_gate: bool = False,
        standardize_pharm: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_graph = True
        self.use_pharm = True
        self.use_mut = True
        self.mut_hidden = int(mut_hidden)
        self.pharm_embedding_dim = int(pharm_embedding_dim)
        self.use_pharm_gate = bool(use_pharm_gate)
        self.standardize_pharm = bool(standardize_pharm)
        self.dropout = float(dropout)
        self.heads = tuple(heads)
        pharma_hidden = 256 if self.pharm_embedding_dim == 128 else 64

        self.node_encoder = nn.Sequential(
            nn.Linear(NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout * 0.5)
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(EDGE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU()
        )
        self.gnn_layers = nn.ModuleList([
            GATv2Conv(hidden_dim, hidden_dim, heads=h, concat=False, edge_dim=hidden_dim, dropout=dropout)
            for h in self.heads
        ])
        self.gnn_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in self.heads])

        self.pharma_encoder = nn.Sequential(
            nn.Linear(PHARM_DIM, pharma_hidden), nn.LayerNorm(pharma_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(pharma_hidden, self.pharm_embedding_dim),
            nn.LayerNorm(self.pharm_embedding_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        if self.use_pharm_gate:
            # One learned global gate per pharmacophore dimension. Bias 2 starts gates
            # near open (sigmoid(2)=0.881) while allowing training to suppress noise.
            self.pharm_gate_logits = nn.Parameter(torch.full((self.pharm_embedding_dim,), 2.0))

        self.mutation_encoder = nn.Sequential(
            nn.Linear(MUT_DIM, mut_hidden), nn.LayerNorm(mut_hidden), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(mut_hidden, mut_hidden), nn.LayerNorm(mut_hidden), nn.ReLU(),
        )

        self.fusion_dim = hidden_dim + self.pharm_embedding_dim + mut_hidden
        self.regressor = nn.Sequential(
            nn.Linear(self.fusion_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

    def graph_embedding(self, data) -> torch.Tensor:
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

    def encode(self, data, return_parts: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        graph = self.graph_embedding(data)
        batch_size = graph.size(0)
        pharm = self.pharma_encoder(data.ph3d.view(batch_size, PHARM_DIM))
        out = {"graph": graph, "pharm_before_gate": pharm}
        if self.use_pharm_gate:
            gate = torch.sigmoid(self.pharm_gate_logits).view(1, -1)
            pharm = pharm * gate
            out["pharm_gate"] = gate.expand(batch_size, -1)
        mutation = self.mutation_encoder(data.mut.view(batch_size, MUT_DIM))
        fused = torch.cat([graph, pharm, mutation], dim=1)
        out.update({"pharm": pharm, "mutation": mutation, "fused": fused})
        return out if return_parts else fused

    def forward(self, data) -> torch.Tensor:
        return self.regressor(self.encode(data)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
