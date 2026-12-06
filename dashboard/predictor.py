"""Causal inference from a single standardized vibration CSV."""
import csv
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from itertools import groupby

import numpy as np

from bearing_rul.data.lobo_preprocessing import inverse_target
from bearing_rul.features.fixed_features import FEATURE_NAMES, FEATURE_SET_SHA256, extract_feature_vector
from dashboard.artifact_io import json_file, read_checkpoint

COLUMNS = ("elapsed_seconds", "horizontal", "vertical")
SAMPLES = 2560
FREQUENCY = 25600
INTERVAL = 60
SEQUENCE_LENGTHS = {"lstm": 20, "gru": 10}


@dataclass(frozen=True)
class Upload:
    timestamps: tuple[int, ...]
    signal: np.ndarray


def parse_upload(content, minimum=max(SEQUENCE_LENGTHS.values())):
    """Validate acquisition order and keep the last required vibration snapshots."""
    timestamps = []
    signals = np.empty((minimum, SAMPLES, 2), dtype=np.float64)
    with TextIOWrapper(BytesIO(content), encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        try:
            if tuple(next(rows, ())) != COLUMNS:
                raise ValueError(f"CSV headers must be {', '.join(COLUMNS)}, in that order.")

            def observations():
                for row in rows:
                    if len(row) != len(COLUMNS):
                        raise ValueError(f"Row {rows.line_num} must have exactly three values.")
                    try:
                        elapsed, horizontal, vertical = map(float, row)
                    except ValueError as exc:
                        raise ValueError(f"Row {rows.line_num} contains a missing or nonnumeric value.") from exc
                    if not elapsed.is_integer() or not 0 <= elapsed <= 2**53 - 1:
                        raise ValueError(f"Row {rows.line_num} needs a nonnegative whole elapsed timestamp.")
                    yield int(elapsed), (horizontal, vertical)

            for timestamp, snapshot in groupby(observations(), key=lambda row: row[0]):
                if timestamps and timestamp <= timestamps[-1]:
                    raise ValueError("Snapshot timestamps must be in chronological order and grouped together.")
                if timestamps and timestamp - timestamps[-1] != INTERVAL:
                    raise ValueError("Consecutive snapshot timestamps must be exactly 60 seconds apart.")
                samples = signals[len(timestamps) % minimum]
                count = 0
                for count, (_, pair) in enumerate(snapshot, start=1):
                    if count > SAMPLES:
                        break
                    samples[count - 1] = pair
                if count != SAMPLES:
                    raise ValueError(f"Snapshot at {timestamp} seconds must contain exactly {SAMPLES:,} samples.")
                if not np.isfinite(samples).all():
                    raise ValueError(f"Snapshot at {timestamp} seconds contains a missing or infinite measurement.")
                timestamps.append(timestamp)
        except (UnicodeError, csv.Error) as exc:
            raise ValueError("The file is not a readable UTF-8 CSV.") from exc
    if len(timestamps) < minimum:
        raise ValueError(f"At least {minimum} consecutive snapshots are required. Found {len(timestamps)}.")
    return Upload(tuple(timestamps), np.roll(signals, -(len(timestamps) % minimum), axis=0))


def extract_upload_features(upload):
    features = np.stack([extract_feature_vector(snapshot, FREQUENCY) for snapshot in upload.signal])
    if features.shape != (len(upload.signal), len(FEATURE_NAMES)) or not np.isfinite(features).all():
        raise ValueError("The original feature extractor did not return 48 finite features per snapshot.")
    return features


def load_application_pair(config_path, phase8, *, case="default"):
    config = json_file(config_path)
    plan = json_file(phase8 / "RUN_CONFIG.json")["plan"]
    entries = config["checkpoint_pairs"][case]
    if (config["feature_registry_sha256"] != FEATURE_SET_SHA256
            or plan["feature_names"] != list(FEATURE_NAMES)
            or set(entries) != set(SEQUENCE_LENGTHS)
            or len({(entry["fold"], entry["seed"]) for entry in entries.values()}) != 1):
        raise ValueError("The configured models do not form a verified matched checkpoint pair.")
    checkpoints = {}
    for model, length in SEQUENCE_LENGTHS.items():
        entry = entries[model]
        if entry["model"] != model or plan["models"][model]["sequence_length"] != length:
            raise ValueError(f"The saved {model.upper()} architecture or sequence length does not match the application.")
        checkpoints[model] = read_checkpoint(phase8, entry, plan)
    return checkpoints


def predict_upload(upload, checkpoints):
    """Run both frozen checkpoints at the latest timestamp, in RUL minutes."""
    import torch

    features = extract_upload_features(upload)
    results = {}
    for name in SEQUENCE_LENGTHS:
        model, identity, mean, scale, target_scale = checkpoints[name]
        length = identity["settings"]["sequence_length"]
        if length != SEQUENCE_LENGTHS[name] or len(features) < length:
            raise ValueError(f"Insufficient compatible history for {name.upper()}.")
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = ((features[-length:] - mean) / scale).astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError("The vibration measurements produced nonfinite scaled features.")
        tensor = torch.from_numpy(normalized[None, :, :])
        model.eval()
        with torch.inference_mode():
            scaled = float(model(tensor).item())
        minutes = float(inverse_target(np.asarray(scaled, dtype=np.float64), target_scale))
        if not np.isfinite(minutes) or minutes < 0:
            raise ValueError(f"{name.upper()} did not produce a finite, nonnegative RUL estimate.")
        results[name] = {
            "elapsed_seconds": upload.timestamps[-1],
            "shape": tuple(tensor.shape),
            "scaled_prediction": scaled,
            "target_scale_minutes": target_scale,
            "minutes": minutes,
        }
    return results
