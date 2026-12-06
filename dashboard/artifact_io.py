"""Read-only adapters for Phase 9 evidence and the frozen Phase 8 checkpoints."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bearing_rul.data.integrated import load_pronostia_snapshot
from bearing_rul.data.xjtu_loader import load_vibration_csv
from bearing_rul.features.fixed_features import FEATURE_NAMES, FEATURE_SET_SHA256

PROTOCOL = "phase9_fixed_integrated_lobo_direct_rul_v1"
MODELS = ("lstm", "gru")
MACRO = {"macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes"}
TRAJECTORY = {"bearing_id", "fold", "elapsed_seconds", "rul_minutes", "predicted_rul_minutes"}
METRICS = {"model", "seed_scope", "seed"} | MACRO
COLUMNS = {
    "overall": METRICS,
    "dataset": METRICS | {"dataset_source"},
    "condition": METRICS | {"dataset_source", "condition"},
    "per_bearing": {"bearing_id", "model", "seed", "dataset_source", "mae_minutes", "rmse_minutes",
                    "prediction_bias_minutes", "recorded_lifetime_minutes", "window_count"},
    "neural_timeseries": TRAJECTORY | {"model", "seed", "dataset_source", "condition", "checkpoint_sha256"},
    "benchmark_timeseries": TRAJECTORY | {"dataset_source"},
    "benchmark": {"scope", "dataset_source", "model", "mae_minutes", "rmse_minutes",
                  "prediction_bias_minutes", "bearing_id", "window_count"} | MACRO,
    "benchmark_comparison": {"model", "scope", "seed_scope", "bearings_with_lower_mae", "eligible_bearings",
                             "relative_mae_improvement_percent"},
    "seed_stability": {"scope", "model", "mean_mae_minutes", "sd_mae_minutes", "mean_rmse_minutes",
                       "sd_rmse_minutes", "bearing_id"},
    "ranges": METRICS | {"scope", "dataset_source", "range_label", "rul_range", "eligible_bearings",
                         "unique_observations"},
    "bias": METRICS | {"scope", "dataset_source", "macro_underprediction_fraction", "macro_overprediction_fraction"},
    "historical_comparison": {"model", "scope", "seed_scope", "historical_macro_mae_minutes",
                              "current_macro_mae_minutes", "historical_macro_rmse_minutes",
                              "current_macro_rmse_minutes", "relative_mae_improvement_percent"},
    "alignment": {"fold", "seed", "bearing_id", "status", "matched_observations",
                  "first_elapsed_seconds", "last_elapsed_seconds"},
}
CHECKPOINT_KEY = ["fold", "model", "seed"]
DEMO_ATOL = 1e-4
DEMO_RTOL = 1e-6


def json_file(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def within(root, path):
    root = root.resolve()
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Declared path is outside {root.name}: {path}")
    return result


def digest_file(path, expected=None):
    with path.open("rb") as file:
        digest = sha256(file.read()).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return digest


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_version(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def read_evaluation(root):
    tables = {}
    summary = {}
    errors = {}
    try:
        contract = json_file(root / "DASHBOARD_DATA_CONTRACT.json")
        if (contract["protocol"] != PROTOCOL or contract["version"] != 1
                or contract["rul_unit"] != "minutes" or set(contract["models"]) != set(MODELS)
                or contract["neural_timeseries_key"] != [*CHECKPOINT_KEY, "bearing_id", "elapsed_seconds"]
                or contract["benchmark_timeseries_key"] != ["fold", "bearing_id", "elapsed_seconds"]):
            raise ValueError("Phase 9 contract identity, units or prediction keys differ")
        files = contract["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return tables, summary, {"contract": str(exc)}
    try:
        receipt = json_file(within(root, files["verification"]))
        if receipt["status"] != "passed":
            raise ValueError("Independent metric verification did not pass")
        hashes = receipt["artifact_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return tables, summary, {"verification": str(exc)}

    for name, columns in COLUMNS.items():
        try:
            path = within(root, files[name])
            content = path.read_bytes()
            if name != "alignment" and sha256(content).hexdigest() != hashes.get(path.name):
                raise ValueError(f"Results differ from the verified artifact: {path.name}")
            table = pd.read_csv(BytesIO(content), float_precision="round_trip")
            if not columns <= set(table):
                raise ValueError(f"{path.name} lacks {', '.join(sorted(columns - set(table)))}")
            tables[name] = table
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors[name] = str(exc)
    for name in ("neural_timeseries", "benchmark_timeseries"):
        if name not in tables:
            continue
        table = tables[name]
        key = contract[name.split("_")[0] + "_timeseries_key"]
        if table.duplicated(key).any() or not np.isfinite(table[["elapsed_seconds", "rul_minutes",
                                                               "predicted_rul_minutes"]].to_numpy()).all():
            del tables[name]
            errors[name] = "Prediction timestamps repeat or contain invalid RUL values"
    try:
        summary = json_file(within(root, files["summary"]))
        if (summary["protocol"] != PROTOCOL or summary["status"] != "complete"
                or summary["feature_registry_sha256"] != FEATURE_SET_SHA256
                or summary["neural_predictions"] != receipt["neural_predictions"]
                or summary["seeds"] != contract["seeds"] or summary["bearings"] != contract["outer_folds"]):
            raise ValueError("The evaluation summary does not match the verified result contract")
        for metric in summary["overall"]:
            if "overall" not in tables:
                break
            official = tables["overall"].loc[tables["overall"].seed_scope.eq(contract["primary_seed_scope"])
                                              & tables["overall"].model.eq(metric["model"])]
            if len(official) != 1 or not np.allclose(
                [metric[key] for key in sorted(MACRO)], official[sorted(MACRO)].to_numpy().ravel(),
                atol=1e-9, rtol=1e-10,
            ):
                raise ValueError("Summary metrics differ from the verified overall table")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        summary = {}
        errors["summary"] = str(exc)
    return tables, summary, errors


def read_features(directory):
    meta = json_file(directory / "dataset.json")
    path = within(directory, meta["matrix"])
    content = path.read_bytes()
    if (sha256(content).hexdigest() != meta["matrix_sha256"] or meta["feature_registry_sha256"] != FEATURE_SET_SHA256
            or meta["feature_names"] != list(FEATURE_NAMES)):
        raise ValueError("Integrated feature matrix or registry differs from its manifest")
    return pd.read_csv(BytesIO(content), float_precision="round_trip").sort_values(
        ["bearing_id", "elapsed_seconds"], ignore_index=True,
    ), meta


def raw_snapshot_path(root, record):
    if record.dataset_source == "XJTU-SY":
        base = root / "data/raw/XJTU-SY_Bearing_Datasets"
        rel = Path(record.condition) / record.original_bearing_id / record.snapshot_file
    else:
        base = root / "data/raw/pronostia/complete_training/Learning_set"
        rel = Path(record.original_bearing_id) / record.snapshot_file
    return within(base, rel)


def read_snapshot(path, source, samples):
    signal = load_vibration_csv(path) if source == "XJTU-SY" else load_pronostia_snapshot(path)[0]
    if len(signal) < samples:
        raise ValueError("Raw snapshot is shorter than the harmonized observation")
    return signal[:samples]


def comparison_rows(neural, benchmark, bearing, seed):
    selected = neural.loc[neural.bearing_id.eq(bearing) & neural.seed.eq(seed)]
    base = benchmark.loc[benchmark.bearing_id.eq(bearing)].sort_values("elapsed_seconds")
    key = ["fold", "bearing_id", "elapsed_seconds"]
    if base.empty or selected.empty or set(selected.model) != set(MODELS):
        raise ValueError("A matched LSTM, GRU and benchmark trajectory is required")
    view = base[[*key, "rul_minutes", "predicted_rul_minutes"]].rename(
        columns={"predicted_rul_minutes": "Lifetime benchmark"},
    ).reset_index(drop=True)
    for model in MODELS:
        part = selected.loc[selected.model.eq(model)].sort_values("elapsed_seconds").reset_index(drop=True)
        if (not part[key].equals(view[key]) or
                not np.array_equal(part.rul_minutes.to_numpy(), view.rul_minutes.to_numpy())):
            raise ValueError("The models and benchmark do not share identical outer timestamps and labels")
        view[model.upper()] = part.predicted_rul_minutes
    return view


def read_checkpoint(phase8, entry, plan):
    import torch

    from bearing_rul.models.gru import GRURegressor
    from bearing_rul.models.lstm import LSTMRegressor

    checkpoint_path = within(phase8, entry["checkpoint"])
    scaler_path = within(phase8, entry["scalers"])
    digest_file(checkpoint_path, entry["checkpoint_sha256"])
    digest_file(scaler_path, entry["scalers_sha256"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    scales = json_file(scaler_path)
    identity = checkpoint["identity"]
    config = identity["settings"]
    fold = plan["folds"][entry["fold"]]
    if (any(identity[key] != entry[key] for key in CHECKPOINT_KEY)
            or identity["reserved_outer_bearing"] != entry["outer_bearing_reserved"]
            or fold["test"] != [entry["outer_bearing_reserved"]]
            or identity["training_bearings"] != fold["train"] or identity["validation_bearings"] != fold["val"]
            or identity["sampler"] != "A" or entry["verification"] != "passed"
            or fingerprint(fold) != entry["fold_sha256"] or fingerprint(config) != entry["settings_sha256"]
            or config != dict(plan["models"][entry["model"]], seed=int(entry["seed"]))
            or fingerprint(plan) != entry["plan_sha256"]
            or any(identity[key] != entry[key] for key in ("fold_sha256", "settings_sha256", "plan_sha256",
                                                           "dataset_sha256", "feature_registry_sha256"))
            or identity["dataset_sha256"] != plan["dataset_sha256"]
            or identity["feature_registry_sha256"] != FEATURE_SET_SHA256
            or checkpoint["best_step"] != int(entry["best_step"])
            or checkpoint["scalers"] != scales or scales["feature_names"] != list(FEATURE_NAMES)):
        raise ValueError("Checkpoint, scaler, fold or registered features do not match the frozen index")
    mean = np.asarray(scales["feature_mean"], dtype=float)
    std = np.asarray(scales["feature_scale"], dtype=float)
    target_scale = float(scales["target_scale_minutes"])
    if (mean.shape != (len(FEATURE_NAMES),) or std.shape != mean.shape or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or (std <= 0).any() or not np.isfinite(target_scale) or target_scale <= 0):
        raise ValueError("Training-only scaler contains invalid values")
    torch.set_num_threads(2)
    constructor = {"lstm": LSTMRegressor, "gru": GRURegressor}[entry["model"]]
    model = constructor(len(FEATURE_NAMES), config["hidden_size"], config["num_layers"],
                        config["output_activation"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), identity, mean, std, target_scale


def causal_tensor(frame, bearing, elapsed, length, mean, scale):
    import torch

    earlier = frame.loc[frame.bearing_id.eq(bearing) & frame.elapsed_seconds.le(elapsed)].sort_values("elapsed_seconds")
    history = earlier.tail(length)
    ages = history.elapsed_seconds.to_numpy()
    if len(ages) != length or not np.array_equal(ages, elapsed - 60 * np.arange(length - 1, -1, -1)):
        raise ValueError("The selected time does not end a complete causal sequence on the minute grid")
    features = history.loc[:, FEATURE_NAMES].to_numpy(dtype=np.float64)
    normalized = ((features - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("The selected inputs contain invalid scaled features")
    return history, torch.from_numpy(normalized[None, :, :])


def live_forward(checkpoint, frame, bearing, elapsed, saved_prediction):
    import torch

    from bearing_rul.data.lobo_preprocessing import inverse_target

    model, identity, mean, std, target_scale = checkpoint
    if (bearing != identity["reserved_outer_bearing"] or elapsed < identity["minimum_scoring_minute"] * 60):
        raise ValueError("The demonstration timestamp is outside this checkpoint's scored outer trajectory")
    history, tensor = causal_tensor(frame, bearing, elapsed, identity["settings"]["sequence_length"], mean, std)
    with torch.inference_mode():
        raw = float(model(tensor).item())
    minutes = float(inverse_target(np.asarray(max(raw, 0), dtype=np.float64), target_scale))
    if not np.isfinite(minutes):
        raise ValueError("The forward pass returned a nonfinite prediction")
    return {
        "history": history, "tensor": tensor, "scaled_prediction": raw, "minutes": minutes,
        "target_scale": target_scale, "delta": minutes - saved_prediction,
        "matches": bool(np.isclose(minutes, saved_prediction, rtol=DEMO_RTOL, atol=DEMO_ATOL)),
    }
