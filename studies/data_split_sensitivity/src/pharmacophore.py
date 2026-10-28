"""Leakage-safe pharmacophore scaling utilities."""

from typing import Iterable, Tuple

import torch

from src.feature import PHARM_DIM


def fit_pharmacophore_scaler(data_list: Iterable) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit one mean and population SD per feature using training samples only."""
    matrix = torch.cat([item.ph3d.view(1, PHARM_DIM).float().cpu() for item in data_list], dim=0)
    mean = matrix.mean(dim=0)
    std = matrix.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return mean, std


def apply_pharmacophore_scaler(data_list: Iterable, mean, std) -> None:
    """Apply a previously fitted scaler in place."""
    mean = torch.as_tensor(mean, dtype=torch.float32).view(1, PHARM_DIM)
    std = torch.as_tensor(std, dtype=torch.float32).view(1, PHARM_DIM)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    for item in data_list:
        item.ph3d = (item.ph3d.float().view(1, PHARM_DIM) - mean) / std


def scaler_to_lists(mean, std) -> dict:
    return {
        "pharm_mean": torch.as_tensor(mean).view(-1).tolist(),
        "pharm_std": torch.as_tensor(std).view(-1).tolist(),
    }
