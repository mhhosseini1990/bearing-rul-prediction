"""Reproduce the separate fixed48 XJTU-SY / PRONOSTIA LOBO preparation."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import train as baseline
from bearing_rul.data.integrated import build_matrix, history_inventory, validate_matrix
from bearing_rul.features.fixed_features import FEATURE_NAMES, FEATURE_SET_SHA256

DEFAULT_XJTU = ROOT / "data/raw/XJTU-SY_Bearing_Datasets"
DEFAULT_PRONOSTIA = ROOT / "data/raw/pronostia/complete_training/Learning_set"
DEFAULT_ARCHIVE = ROOT / "data/raw/pronostia/package_contents/Training_set.zip"
DEFAULT_BASELINE = ROOT / "data/processed/xjtu_fixed_features_48.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/phase_1_4"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, frame):
    frame.to_csv(path, index=False, mode="x", float_format="%.17g")


def extract(args):
    original, digest = baseline.validate_inputs(args.baseline)
    if not args.training_archive.is_file():
        print(f"Official archive unavailable for CRC verification: {args.training_archive}", flush=True)
    archive = args.training_archive if args.training_archive.is_file() else None
    histories = history_inventory(args.xjtu, original, args.pronostia, archive)
    print(f"Checking and extracting {len(histories)} bearing histories", flush=True)
    frame, native, manifest = build_matrix(histories, args.workers)
    write_csv(args.output / "DATASET_MANIFEST.csv", manifest)
    for row in manifest.loc[~manifest.training_eligible].itertuples(index=False):
        print(f"Excluded {row.bearing_id}. {row.issue}", flush=True)
    combined = frame.dataset_source.nunique() == 2
    filename = "integrated_fixed48.csv" if combined else "single_source_fixed48.csv"
    if frame.empty:
        raise ValueError(f"No valid histories. See {args.output / 'DATASET_MANIFEST.csv'}")
    write_csv(args.output / filename, frame)
    if not native.empty:
        write_csv(args.output / "pronostia_native_fixed48.csv", native)
    validate_matrix(pd.read_csv(args.output / filename, float_precision="round_trip"))
    write_json(args.output / "dataset.json", {
        "matrix": filename, "matrix_sha256": baseline.sha256_file(args.output / filename),
        "mode": "combined" if combined else "single_source",
        "baseline_csv_sha256": digest, "feature_registry_sha256": FEATURE_SET_SHA256,
        "feature_names": list(FEATURE_NAMES), "rul_unit": "minutes", "sequence_step_seconds": 60,
        "accelerometer_unit": "g", "sampling_frequency_hz": 25600, "input_samples": 2560,
    })
    print(f"Validated {filename} with {len(frame)} rows", flush=True)


def smoke_loaders(windows, models, target_scale, batch_size, sequence_length, seed):
    import torch

    evidence = {}
    for partition, batch in windows.items():
        if not len(batch.inputs):
            raise ValueError(f"{partition} has no eligible windows for length {sequence_length}")
        sampling_seed = seed if partition == "train" else None
        x, y = next(iter(batch.loader(target_scale, batch_size, sampling_seed=sampling_seed)))
        expected = (len(x), sequence_length, len(FEATURE_NAMES))
        if tuple(x.shape) != expected or tuple(y.shape) != (len(x), 1):
            raise ValueError(f"{partition}: invalid batch shape")
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(f"{partition}: non-finite batch")
        with torch.inference_mode():
            for name, model in models.items():
                output = model(x)
                if output.shape != y.shape or not torch.isfinite(output).all():
                    raise ValueError(f"{name}, {partition}: invalid forward pass")
        evidence[partition] = {"input": list(x.shape), "target_and_output": list(y.shape)}
    return evidence


def prepare(output):
    destination = output / "lobo"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".lobo-", dir=output) as temporary:
        prepared = Path(temporary) / "lobo"
        prepared.mkdir()
        prepare_folds(output, prepared)
        prepared.rename(destination)


def prepare_folds(output, prepared):
    import numpy as np
    import torch

    from bearing_rul.data.lobo import build_lobo, verify_lobo
    from bearing_rul.data.lobo_preprocessing import (
        SEQUENCE_LENGTHS, fit_feature_scaler, fit_target_scale, fold_rows, inverse_target, make_windows,
    )
    from bearing_rul.data.window_sampling import bearing_sampler

    dataset = json.loads((output / "dataset.json").read_text(encoding="utf-8"))
    matrix = output / dataset["matrix"]
    if (dataset["matrix_sha256"] != baseline.sha256_file(matrix) or
            dataset["feature_registry_sha256"] != FEATURE_SET_SHA256 or
            dataset["feature_names"] != list(FEATURE_NAMES)):
        raise ValueError("Dataset provenance does not match the stored matrix and feature registry")
    frame = pd.read_csv(matrix, float_precision="round_trip")
    validate_matrix(frame)
    bearing_columns = ["bearing_id", "dataset_source", "condition"]
    bearings = frame[bearing_columns].drop_duplicates()
    folds = build_lobo(bearings)
    if folds != build_lobo(bearings.sample(frac=1, random_state=42)):
        raise ValueError("LOBO varies with bearing row order")
    verify_lobo(folds, bearings.bearing_id)
    write_json(prepared / "lobo_splits.json", {
        "protocol": "fixed48_direct_rul_lobo_v1", "matrix_sha256": dataset["matrix_sha256"],
        "feature_registry_sha256": FEATURE_SET_SHA256, "models": list(baseline.MODELS),
        "seeds": list(baseline.SEEDS), "sequence_lengths": list(SEQUENCE_LENGTHS),
        "bearings": bearings.sort_values("bearing_id").to_dict("records"), "folds": folds,
    })

    torch.set_num_threads(1)
    torch.manual_seed(baseline.SEEDS[0])
    models = {name: constructor(48, 32, 1, "softplus").eval() for name, constructor in baseline.MODELS.items()}
    fold_stats, sampling_stats, scaler_meta, smoke = [], [], {}, {}
    for fold, split in folds.items():
        rows = fold_rows(frame, split)
        scaler = fit_feature_scaler(rows["train"])
        if scaler.n_samples_seen_ != len(rows["train"]):
            raise ValueError(f"{fold}: scaler fitting row count disagrees with training partition")
        fold_meta = {
            "train_bearings": split["train"], "train_rows": len(rows["train"]),
            "mean": scaler.mean_.tolist(), "variance": scaler.var_.tolist(), "scale": scaler.scale_.tolist(),
            "target_scale_minutes": {},
        }
        scaler_meta[fold] = fold_meta
        smoke[fold] = {}
        for length in SEQUENCE_LENGTHS:
            windows = {name: make_windows(part, length, scaler) for name, part in rows.items()}
            train = windows["train"]
            scale = fit_target_scale(train)
            fold_meta["target_scale_minutes"][str(length)] = scale
            for name, batch in windows.items():
                owners = set(batch.trace.bearing_id)
                if owners != set(split[name]) - set(batch.short_bearings):
                    raise ValueError(f"{fold}, {name}: window bearing assignments disagree with the split")
                if not np.allclose(inverse_target((batch.rul_minutes / scale).astype(np.float32), scale),
                                   batch.rul_minutes, rtol=2e-7, atol=1e-6):
                    raise ValueError(f"{fold}, {name}: target scaling failed round trip")
                fold_stats.append({
                    "fold": fold, "sequence_length": length, "partition": name, "bearings": len(split[name]),
                    "rows": len(rows[name]), "windows": len(batch.inputs),
                    "short_bearings": " ".join(batch.short_bearings),
                    "windows_above_training_scale": int((batch.rul_minutes > scale).sum()),
                })
            available = train.trace.bearing_id.value_counts()
            for seed in baseline.SEEDS:
                sampled = train.trace.bearing_id.iloc[list(bearing_sampler(train.trace.bearing_id, seed))].value_counts()
                for bearing in split["train"]:
                    sampling_stats.append({
                        "fold": fold, "sequence_length": length, "seed": seed, "bearing_id": bearing,
                        "available_windows": int(available.get(bearing, 0)),
                        "sampled_windows": int(sampled.get(bearing, 0)),
                    })
            smoke[fold][str(length)] = smoke_loaders(windows, models, scale, 128, length, baseline.SEEDS[0])
        print(f"Prepared and checked {fold}", flush=True)

    write_json(prepared / "fold_scalers.json", {
        "matrix_sha256": dataset["matrix_sha256"], "feature_names": list(FEATURE_NAMES),
        "scaler": "StandardScaler", "target_rule": "max(training_window_endpoint_q95_minutes, 1.0)",
        "folds": scaler_meta,
    })
    write_csv(prepared / "partition_counts.csv", pd.DataFrame(fold_stats))
    write_csv(prepared / "sampling_counts.csv", pd.DataFrame(sampling_stats))
    write_json(prepared / "smoke_test.json", smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xjtu", type=Path, default=DEFAULT_XJTU)
    parser.add_argument("--pronostia", type=Path, default=DEFAULT_PRONOSTIA)
    parser.add_argument("--training-archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("all", "extract", "prepare"), default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage in ("all", "extract"):
        args.output.mkdir(parents=True, exist_ok=False)
        extract(args)
    if args.stage in ("all", "prepare"):
        prepare(args.output)


if __name__ == "__main__":
    main()
