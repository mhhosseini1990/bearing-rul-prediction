"""Run the Phase 5 tiny-overfit gate and three matched validation-only pilot folds."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
import torch

from experiments import ROOT
from experiments.provenance import PILOT_RUNNER, PILOT_TRAINER, historical_source_sha256

from scripts.train import sha256_file, validate_inputs
from bearing_rul.data.lobo import verify_lobo
from bearing_rul.data.lobo_preprocessing import fit_feature_scaler, fit_target_scale, make_windows
from bearing_rul.features.fixed_features import FEATURE_NAMES, FEATURE_SET_SHA256
from bearing_rul.training.pilot_training import MODELS, fit_pilot, lifetime_baseline, score, tiny_overfit

SETTINGS = ROOT / "configs/experiments/phase5_initial_training.json"
LOBO = ROOT / "configs/experiments/integrated_lobo.json"
BASELINE = ROOT / "data/processed/xjtu_fixed_features_48.csv"
INTEGRATED = ROOT / "data/processed/phase_1_4"
OUTPUT = ROOT / "outputs/phase_5"
XJTU = "XJTU-SY"
EXPERIMENTS = {
    "A": {"training_sources": [XJTU], "samples_per_observation": 32768},
    "B": {"training_sources": [XJTU], "samples_per_observation": 2560},
    "C": {"training_sources": [XJTU, "PRONOSTIA"], "samples_per_observation": 2560},
}
KEY = ["bearing_id", "observation_index", "elapsed_seconds", "rul_minutes"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_pilots(baseline, integrated_dir, config):
    protocol = load_json(LOBO)
    meta = pd.DataFrame(protocol["bearings"]).set_index("bearing_id")
    folds = protocol["folds"]
    verify_lobo(folds, meta.index)
    if len(folds) != 21 or config["sequence_length"] not in protocol["sequence_lengths"]:
        raise ValueError("Phase 5 requires the existing 21-fold LOBO protocol")

    # Median lexicographic bearing ID within each operating condition.
    # Only identities, source and condition determine the three choices.
    pilots = {}
    xjtu_ids = set(meta.index[meta.dataset_source == XJTU])
    for condition, group in meta.loc[sorted(xjtu_ids)].groupby("condition"):
        ids = sorted(group.index)
        outer_test = ids[len(ids) // 2]
        fold, split = next((name, split) for name, split in folds.items() if split["test"] == [outer_test])
        val = sorted(xjtu_ids.intersection(split["val"]))
        xjtu_train = sorted(xjtu_ids.intersection(split["train"]))
        if not val or (set(xjtu_train) | set(val) | {outer_test}) != xjtu_ids:
            raise ValueError(f"{fold} cannot support matched XJTU-SY treatments")
        pilots[fold] = {
            "condition": condition, "outer_test": outer_test, "validation": val,
            "reserved_validation": sorted(set(split["val"]) - set(val)),
            "training": {name: split["train"] if name == "C" else xjtu_train for name in EXPERIMENTS},
        }

    dataset = load_json(integrated_dir / "dataset.json")
    matrix = integrated_dir / dataset["matrix"]
    matrix_hash = sha256_file(matrix)
    original, baseline_hash = validate_inputs(baseline)
    if (
        dataset["feature_registry_sha256"] != FEATURE_SET_SHA256
        or protocol["feature_registry_sha256"] != FEATURE_SET_SHA256
        or dataset["feature_names"] != list(FEATURE_NAMES)
        or not matrix_hash == dataset["matrix_sha256"] == protocol["matrix_sha256"]
        or baseline_hash != dataset["baseline_csv_sha256"]
        or dataset["input_samples"] != 2560 or dataset["sequence_step_seconds"] != 60
    ):
        raise ValueError("Feature data provenance disagrees with Phase 4")
    short = pd.read_csv(matrix, float_precision="round_trip")
    if tuple(short.columns[-len(FEATURE_NAMES):]) != FEATURE_NAMES:
        raise ValueError("Integrated matrix feature order differs from the registry")
    short = short.sort_values(["bearing_id", "elapsed_seconds"], ignore_index=True)
    xjtu = short[short.dataset_source == XJTU]
    original["bearing_id"] = XJTU + ":" + original.bearing_id
    original["observation_index"] = original.step
    original["elapsed_seconds"] = original.elapsed_minutes * 60
    # Align full-length feature rows to the same physical observations and minute labels.
    full = xjtu.drop(columns=list(FEATURE_NAMES)).merge(
        original[[*KEY, *FEATURE_NAMES]], on=KEY, how="outer", validate="one_to_one", indicator=True,
    )
    if not full.pop("_merge").eq("both").all():
        raise ValueError("XJTU-SY full and harmonized matrices do not match by observation and target")
    full = full.sort_values(["bearing_id", "elapsed_seconds"], ignore_index=True)
    provenance = {
        "baseline_features": str(baseline), "baseline_sha256": baseline_hash,
        "integrated_features": str(matrix), "integrated_sha256": matrix_hash,
        "lobo_config": str(LOBO.relative_to(ROOT)), "lobo_sha256": sha256_file(LOBO),
        "feature_registry_sha256": FEATURE_SET_SHA256, "feature_names": list(FEATURE_NAMES),
    }
    return pilots, {"A": full, "B": short, "C": short}, provenance


def prepare_treatment(frame, pilot, experiment, config):
    train_rows = frame[frame.bearing_id.isin(pilot["training"][experiment])]
    val_rows = frame[frame.bearing_id.isin(pilot["validation"])]
    if set(train_rows.bearing_id) != set(pilot["training"][experiment]) or (
        set(val_rows.bearing_id) != set(pilot["validation"])
    ):
        raise ValueError(f"{experiment}: missing training or validation bearings")
    scaler = fit_feature_scaler(train_rows)
    train = make_windows(train_rows, config["sequence_length"], scaler)
    val = make_windows(val_rows, config["sequence_length"], scaler)
    if train.short_bearings or val.short_bearings or not len(train.inputs) or not len(val.inputs):
        raise ValueError(f"{experiment}: missing eligible windows for a pilot bearing")
    return train_rows, train, val, scaler, fit_target_scale(train)


def write_tiny(output, train, scale, config):
    summaries, curves, predictions = [], [], []
    for model in MODELS:
        summary, curve, prediction = tiny_overfit(train, scale, model, config)
        summaries.append(summary)
        curves.append(curve)
        predictions.append(prediction)
        print(f"Tiny overfit {model} passed. MAE {summary['final_mae_minutes']:.3f} min", flush=True)
    pd.concat(curves, ignore_index=True).to_csv(output / "loss.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "results.csv", index=False)


def write_pilot(output, prepared, fold, experiment, model, config, pilot, provenance):
    train_rows, train, val, scaler, scale = prepared
    if model == "lifetime_baseline":
        predictions = lifetime_baseline(train_rows, val)
        summary = {
            "training_windows": len(train.inputs), "validation_windows": len(val.inputs),
            "ticks_without_lifetime_support": int(predictions.training_bearings_at_risk.eq(0).sum()),
            "optimizer_steps_per_epoch": 0, "total_optimizer_steps": 0,
        }
    else:
        state, predictions, curve, bearing_curve, summary = fit_pilot(train, val, scale, model, config)
        curve.to_csv(output / "loss.csv", index=False)
        bearing_curve.to_csv(output / "per_epoch_validation.csv", index=False)
        torch.save({
            "model": model, "model_state_dict": state, "config": config,
            "feature_names": list(FEATURE_NAMES), "feature_mean": scaler.mean_.tolist(),
            "feature_scale": scaler.scale_.tolist(), "target_scale_minutes": scale,
            "train_bearings": pilot["training"][experiment], "validation_bearings": pilot["validation"],
            "fold": fold, "experiment": experiment, "best_epoch": summary["best_epoch"],
            "matrix_sha256": provenance["baseline_sha256" if experiment == "A" else "integrated_sha256"],
            "feature_registry_sha256": FEATURE_SET_SHA256,
        }, output / "checkpoint.pt")
    per_bearing = score(predictions)
    identity = {"fold": fold, "experiment": experiment, "model": model}
    summary.update(
        **identity, validation_bearings=len(per_bearing), training_bearings=len(pilot["training"][experiment]),
        val_macro_mae_minutes=per_bearing.mae_minutes.mean(),
        val_macro_rmse_minutes=per_bearing.rmse_minutes.mean(),
    )
    write_json(output / "summary.json", summary)
    per_bearing.assign(**identity).to_csv(output / "per_bearing.csv", index=False)
    predictions.assign(**identity).to_csv(output / "predictions.csv", index=False)
    print(f"{fold} {experiment} {model} validation MAE {summary['val_macro_mae_minutes']:.2f} min", flush=True)


def initialize_run(output, run_config):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "RUN_CONFIG.json"
    if path.exists():
        if load_json(path) != run_config:
            raise ValueError("Existing Phase 5 output uses a different configuration, input or implementation")
    else:
        if any(output.iterdir()):
            raise FileExistsError(f"Use an empty Phase 5 output directory: {output}")
        write_json(path, run_config)


def save_job(destination, writer, *args):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase5-", dir=destination.parent) as temp:
        pending = Path(temp) / "job"
        pending.mkdir()
        writer(pending, *args)
        pending.rename(destination)


def run(args):
    config = load_json(SETTINGS)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    pilots, frames, provenance = load_pilots(args.baseline, args.integrated, config)
    first = next(iter(pilots))
    run_config = {
        "settings": config, "provenance": provenance, "pilot_folds": pilots,
        "treatments": EXPERIMENTS, "first_pilot": first, "tiny_source": {"fold": first, "experiment": "B"},
        "fold_selection": "Median lexicographic XJTU-SY bearing identity per operating condition",
        "outer_test_evaluated": False,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "torch": str(torch.__version__), "scikit_learn": sklearn.__version__},
        "implementation_sha256": {
            file: historical_source_sha256(file)
            for file in (PILOT_RUNNER, PILOT_TRAINER,
                         "src/bearing_rul/data/lobo_preprocessing.py", "src/bearing_rul/data/window_sampling.py",
                         "src/bearing_rul/models/lstm.py", "src/bearing_rul/models/gru.py")
        },
    }
    initialize_run(args.output, run_config)
    prepared = prepare_treatment(frames["B"], pilots[first], "B", config)
    save_job(args.output / "tiny", write_tiny, prepared[1], prepared[-1], config)
    if args.through == "tiny":
        return
    for fold, pilot in pilots.items():
        print(f"Matched pilot {fold}, outer XJTU-SY condition {pilot['condition']}", flush=True)
        treatments = {
            name: prepare_treatment(frame, pilot, name, config) for name, frame in frames.items()
        }
        for partition_index in (1, 2):
            common = treatments["A"][partition_index].trace[KEY].reset_index(drop=True)
            for name in ("B", "C"):
                trace = treatments[name][partition_index].trace
                trace = trace[trace.bearing_id.str.startswith(XJTU + ":")][KEY]
                pd.testing.assert_frame_equal(common, trace.reset_index(drop=True))
        for name, data in treatments.items():
            for model in MODELS:
                save_job(args.output / "runs" / fold / name / model, write_pilot,
                         data, fold, name, model, config, pilot, provenance)
            # A and B have identical lifetimes and timestamps. Reuse A's statistical result in B.
            benchmark = treatments["A"] if name == "B" else data
            save_job(args.output / "runs" / fold / name / "lifetime_baseline", write_pilot,
                     benchmark, fold, name, "lifetime_baseline", config, pilot, provenance)
        if args.through == "first":
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--integrated", type=Path, default=INTEGRATED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--through", choices=("tiny", "first", "all"), default="all")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
