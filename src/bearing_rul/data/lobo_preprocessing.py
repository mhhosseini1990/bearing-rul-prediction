"""Build split-local scalers, causal windows and input loaders for LOBO folds."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from bearing_rul.data.lobo import PARTITIONS, verify_partition
from bearing_rul.data.window_sampling import bearing_sampler
from bearing_rul.features.fixed_features import FEATURE_NAMES

SEQUENCE_LENGTHS = (10, 20, 30)


@dataclass
class Windows:
    inputs: np.ndarray
    rul_minutes: np.ndarray
    trace: pd.DataFrame
    short_bearings: tuple[str, ...]

    def loader(self, target_scale, batch_size, *, sampling_seed=None):
        labels = (self.rul_minutes / target_scale).astype(np.float32).reshape(-1, 1)
        dataset = TensorDataset(torch.from_numpy(self.inputs), torch.from_numpy(labels))
        sampler = None if sampling_seed is None else bearing_sampler(self.trace.bearing_id, sampling_seed)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          generator=None if sampling_seed is None else torch.Generator().manual_seed(sampling_seed))


def fold_rows(frame, split):
    verify_partition(split, set(frame.bearing_id))
    return {name: frame.loc[frame.bearing_id.isin(split[name])] for name in PARTITIONS}


def fit_feature_scaler(train):
    return StandardScaler().fit(train.loc[:, FEATURE_NAMES].to_numpy(dtype=np.float64))


def make_windows(rows, sequence_length, scaler):
    if sequence_length not in SEQUENCE_LENGTHS:
        raise ValueError(f"Expected sequence length in {SEQUENCE_LENGTHS}")
    inputs, traces, short = [], [], []
    for bearing, part in rows.groupby("bearing_id", sort=True):
        if len(part) < sequence_length:
            short.append(bearing)
            continue
        if not (np.diff(part.elapsed_seconds) == 60).all():
            raise ValueError(f"{bearing}: cannot window observations outside consecutive minute steps")
        values = scaler.transform(part.loc[:, FEATURE_NAMES].to_numpy(dtype=np.float64)).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{bearing}: non-finite scaled features")
        inputs.append(sliding_window_view(values, sequence_length, axis=0).swapaxes(1, 2))
        start = part.iloc[:len(part) - sequence_length + 1]
        end = part.iloc[sequence_length - 1:].loc[:, [
            "bearing_id", "dataset_source", "observation_index", "elapsed_seconds",
            "recorded_clock_seconds", "rul_minutes", "snapshot_file",
        ]].copy()
        for column in ("observation_index", "elapsed_seconds", "recorded_clock_seconds", "snapshot_file"):
            end[f"start_{column}"] = start[column].to_numpy()
        traces.append(end)
    x = (np.concatenate(inputs) if inputs else
         np.empty((0, sequence_length, len(FEATURE_NAMES)), dtype=np.float32))
    trace = pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(columns=["bearing_id", "rul_minutes"])
    return Windows(x, trace.rul_minutes.to_numpy(dtype=np.float64), trace, tuple(short))


def fit_target_scale(train_windows):
    rul = train_windows.rul_minutes
    if len(rul) == 0 or not np.isfinite(rul).all() or (rul < 0).any():
        raise ValueError("Target scaling requires finite, non-negative training window RUL")
    return max(float(np.quantile(rul, 0.95)), 1.0)


def inverse_target(scaled, target_scale):
    return np.asarray(scaled) * target_scale
