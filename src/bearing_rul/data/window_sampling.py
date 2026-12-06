"""Bearing-balanced, with-replacement sampling shared by both protocols."""

import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler


def bearing_sampler(owners, seed):
    bearings = pd.Series(owners)
    counts = bearings.value_counts()
    weights = bearings.map(lambda bearing: 1.0 / counts[bearing]).to_numpy(dtype=float)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights), replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
