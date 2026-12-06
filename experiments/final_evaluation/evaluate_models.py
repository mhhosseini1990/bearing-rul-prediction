"""Replay the frozen Phase 8 models on their outer bearings and export fixed-protocol results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from experiments.final_evaluation.train_models import (
    FEATURE_NAMES, KEY, MODELS, OUTPUT as PHASE8, ROOT, FinalStudy, atomic_json, load_json,
    scoring_windows, sha256_file, writer_lock,
)
from bearing_rul.data.lobo_preprocessing import Windows, inverse_target
from bearing_rul.training.pilot_training import lifetime_baseline, prediction_frame

OUTPUT = ROOT / "outputs/phase_9"
HISTORICAL = ROOT / "outputs/final/model/fixed48_direct_final"
HISTORICAL_KEYS = ["model", "seed", "bearing_id", "elapsed_seconds"]
IDENTITY = ["fold", "model", "seed"]
SCORING_KEYS = ["fold", "bearing_id", "elapsed_seconds"]
PREDICTION_COLUMNS = [
    "fold", "model", "seed", "bearing_id", "dataset_source", "condition", "speed_rpm", "load_n",
    "observation_index", "elapsed_seconds", "rul_minutes", "predicted_rul_minutes",
    "sequence_length", "checkpoint_sha256",
]
FINGERPRINT = "EVALUATION_INPUTS.json"


def atomic_csv(frame, path):
    pending = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(pending, index=False)
    pending.replace(path)


def check_index(study, preparation, index, replay, ledger):
    expected = set(study.jobs)
    checkpoints = list(index[IDENTITY].itertuples(index=False, name=None))
    if len(checkpoints) != len(expected) or set(checkpoints) != expected:
        raise ValueError("Phase 8 checkpoint index is incomplete, duplicated or outside the frozen schedule")
    if len(replay) != len(expected) or set(replay[IDENTITY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Phase 8 verification ledger is missing or duplicates a planned checkpoint")
    constants = {
        "sampler": study.plan["sampler"], "plan_sha256": study.plan_hash,
        "dataset_sha256": study.plan["dataset_sha256"], "feature_registry_sha256": study.plan["feature_registry_sha256"],
        "minimum_scoring_minute": study.minute, "verification": "passed",
    }
    if any(not index[column].eq(value).all() for column, value in constants.items()):
        raise ValueError("Checkpoint index disagrees with the frozen plan")
    for column in ("plan_sha256", "dataset_sha256", "lobo_sha256", "feature_registry_sha256"):
        expected_value = study.plan_hash if column == "plan_sha256" else study.plan[column]
        if preparation[column] != expected_value:
            raise ValueError(f"Phase 9 preparation disagrees with Phase 8 for {column}")
    if (preparation["common_timestamps"]["elapsed_minute_inclusive"] != study.minute
            or preparation["common_timestamps"]["expected_grid_seconds"] != 60
            or preparation["common_timestamps"]["sequence_length_by_model"] != {
                name: cfg["sequence_length"] for name, cfg in study.settings.items()
            }
            or preparation["feature_names"] != list(FEATURE_NAMES) or preparation["seeds"] != study.seeds
            or preparation["rul_unit"] != "minutes"):
        raise ValueError("Frozen scoring timestamps, seed set or feature configuration differs")
    prior = index.merge(replay, on=IDENTITY, suffixes=("", "_replay"), validate="one_to_one")
    if (not prior.status.eq("passed").all() or not prior.scored_bearings.eq(2).all()
            or not prior.checkpoint_sha256.eq(prior.checkpoint_sha256_replay).all()
            or not prior.best_step.eq(prior.best_step_replay).all()):
        raise ValueError("Phase 8 checkpoint hashes or selected steps differ from replay verification")
    if len(ledger) != 2 * len(expected) or ledger.duplicated([*IDENTITY, "bearing_id"]).any():
        raise ValueError("Phase 8 validation selection ledger is incomplete")
    for job, rows in ledger.groupby(IDENTITY):
        if set(rows.bearing_id) != set(study.folds[job[0]]["val"]):
            raise ValueError(f"{job}: selection ledger uses bearings outside the fold-local validation set")
    prior_ledger = ledger.merge(
        index[[*IDENTITY, "best_step", "fold_sha256", "settings_sha256", "checkpoint_sha256"]],
        on=IDENTITY, suffixes=("", "_index"), validate="many_to_one",
    )
    if any(not prior_ledger[col].eq(prior_ledger[f"{col}_index"]).all()
           for col in ("best_step", "fold_sha256", "settings_sha256", "checkpoint_sha256")):
        raise ValueError("Selection ledger and checkpoint index disagree")


def load_frozen(output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    study = FinalStudy()
    run_config = PHASE8 / "RUN_CONFIG.json"
    if load_json(run_config) != {"plan": study.plan, "plan_sha256": study.plan_hash}:
        raise ValueError("Saved Phase 8 plan disagrees with the current frozen inputs")
    preparation_path = PHASE8 / "PHASE_9_EVALUATION_PREPARATION.json"
    preparation = load_json(preparation_path)
    index_path = PHASE8 / preparation["checkpoint_index"]
    replay_path = PHASE8 / preparation["verification"]
    ledger_path = PHASE8 / preparation["selection_ledger"]
    failed_path = PHASE8 / preparation["failed_verifications"]
    if not pd.read_csv(failed_path).empty:
        raise ValueError("Phase 8 has unresolved verification failures")
    index = pd.read_csv(index_path)
    check_index(study, preparation, index, pd.read_csv(replay_path), pd.read_csv(ledger_path))
    fingerprints = {
        "phase8_plan_sha256": study.plan_hash, "dataset_sha256": study.plan["dataset_sha256"],
        "lobo_sha256": study.plan["lobo_sha256"], "feature_registry_sha256": study.plan["feature_registry_sha256"],
        "input_sha256": {file.name: sha256_file(file) for file in (
            run_config, preparation_path, index_path, replay_path, ledger_path,
        )},
        "minimum_scoring_minute": study.minute, "seeds": study.seeds,
        "inference_device": "cpu",
    }
    destination = output / FINGERPRINT
    if destination.exists() and load_json(destination) != fingerprints:
        raise ValueError("Existing Phase 9 directory belongs to a different frozen evaluation")
    if not destination.exists():
        atomic_json(destination, fingerprints)
    return study, index


def restore(study, row, expected_lifetimes, expected_rows):
    job = row.fold, row.model, int(row.seed)
    identity = study.identity(job)
    if (row.fold_sha256 != identity["fold_sha256"] or row.settings_sha256 != identity["settings_sha256"]
            or row.outer_bearing_reserved != identity["reserved_outer_bearing"]):
        raise ValueError(f"{job}: checkpoint index disagrees with exact fold or settings")
    path = PHASE8 / row.checkpoint
    scales_path = PHASE8 / row.scalers
    if sha256_file(path) != row.checkpoint_sha256 or sha256_file(scales_path) != row.scalers_sha256:
        raise ValueError(f"{job}: checkpoint or scaler hash mismatch")
    saved = load_json(scales_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["identity"] != identity or checkpoint["scalers"] != saved
            or checkpoint["best_step"] != int(row.best_step) or saved["feature_names"] != list(FEATURE_NAMES)
            or saved["training_lifetimes_minutes"] != expected_lifetimes or saved["train_rows"] != expected_rows):
        raise ValueError(f"{job}: checkpoint differs from the verified training-only record")
    scale = saved["target_scale_minutes"]
    mean = np.asarray(saved["feature_mean"], dtype=float)
    std = np.asarray(saved["feature_scale"], dtype=float)
    if (mean.shape != (len(FEATURE_NAMES),) or std.shape != mean.shape or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or not (std > 0).all() or not np.isfinite(scale) or scale <= 0):
        raise ValueError(f"{job}: invalid stored scaling coefficients")
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_, scaler.n_features_in_ = mean, std, len(mean)
    cfg = identity["settings"]
    model = MODELS[row.model](len(mean), cfg["hidden_size"], cfg["num_layers"], cfg["output_activation"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, scaler, scale, cfg


@torch.inference_mode()
def predict(model, windows, scale, batch_size):
    # Prediction batches contain feature tensors only. RUL labels are joined after inference.
    inputs = TensorDataset(torch.from_numpy(windows.inputs))
    raw = torch.cat([model(x).flatten() for (x,) in DataLoader(inputs, batch_size=batch_size)])
    result = inverse_target(raw.clamp_min(0).numpy().astype(float), scale)
    if not np.isfinite(result).all():
        raise ValueError("Outer-test inference yielded a nonfinite prediction")
    return result


def align_windows(windows):
    common = np.intersect1d(windows["lstm"].trace.elapsed_seconds, windows["gru"].trace.elapsed_seconds)
    if not len(common):
        raise ValueError("LSTM and GRU have no common outer scoring timestamps")
    aligned = {}
    for name, data in windows.items():
        mask = data.trace.elapsed_seconds.isin(common).to_numpy()
        aligned[name] = Windows(data.inputs[mask], data.rul_minutes[mask],
                                data.trace.loc[mask].reset_index(drop=True), ())
    pd.testing.assert_frame_equal(aligned["lstm"].trace[KEY], aligned["gru"].trace[KEY])
    return aligned, common


def evaluate(output, study, index):
    all_predictions, benchmarks, alignments = [], [], []
    for fold, entries in index.groupby("fold", sort=True):
        outer_id = study.folds[fold]["test"][0]
        test = study.rows(fold, "test")
        train = study.rows(fold, "train")
        if set(test.bearing_id) != {outer_id} or outer_id in set(train.bearing_id):
            raise ValueError(f"{fold}: outer bearing is missing or appears in the training cohort")
        train_lifetimes = {bearing: float(seconds / 60) for bearing, seconds in
                           train.groupby("bearing_id").failure_elapsed_seconds.first().items()}
        dimensions = test.iloc[0][["dataset_source", "condition", "speed_rpm", "load_n"]].to_dict()
        canonical_timestamps = None
        for seed, pair in entries.groupby("seed", sort=True):
            restored, windows, hashes = {}, {}, {}
            for row in pair.itertuples(index=False):
                model, scaler, scale, cfg = restore(study, row, train_lifetimes, len(train))
                restored[row.model] = model, scale, cfg
                windows[row.model] = scoring_windows(test, cfg["sequence_length"], scaler, study.minute)
                hashes[row.model] = row.checkpoint_sha256
            aligned, timestamps = align_windows(windows)
            alignments.append({
                "fold": fold, "seed": int(seed), "bearing_id": outer_id, **dimensions,
                "observations_before_scoring_minute": int(test.elapsed_seconds.lt(study.minute * 60).sum()),
                "lstm_eligible_windows": len(windows["lstm"].inputs), "gru_eligible_windows": len(windows["gru"].inputs),
                "lstm_unmatched_eligible_windows": len(windows["lstm"].inputs) - len(timestamps),
                "gru_unmatched_eligible_windows": len(windows["gru"].inputs) - len(timestamps),
                "matched_observations": len(timestamps), "first_elapsed_seconds": int(timestamps[0]),
                "last_elapsed_seconds": int(timestamps[-1]), "status": "matched",
            })
            if canonical_timestamps is None:
                # Compute once per fold with training lifetimes and elapsed test age, on the matched times.
                canonical_timestamps = timestamps
                benchmarks.append(lifetime_baseline(train, aligned["lstm"]).assign(
                    fold=fold, model="lifetime_baseline", **dimensions,
                ))
            else:
                np.testing.assert_array_equal(timestamps, canonical_timestamps)
            for name in sorted(restored):
                model, scale, cfg = restored[name]
                all_predictions.append(prediction_frame(
                    aligned[name], predict(model, aligned[name], scale, cfg["batch_size"]),
                ).assign(fold=fold, model=name, seed=int(seed), **dimensions,
                         sequence_length=cfg["sequence_length"], checkpoint_sha256=hashes[name]))
    predictions = pd.concat(all_predictions, ignore_index=True)[PREDICTION_COLUMNS]
    benchmark = pd.concat(benchmarks, ignore_index=True)
    alignment = pd.DataFrame(alignments)
    if (len(predictions[IDENTITY].drop_duplicates()) != 126 or predictions.bearing_id.nunique() != 21
            or len(alignment) != 63 or predictions.duplicated([*IDENTITY, "elapsed_seconds"]).any()
            or not np.isfinite(predictions[["rul_minutes", "predicted_rul_minutes"]].to_numpy()).all()
            or not np.isfinite(benchmark[["rul_minutes", "predicted_rul_minutes"]].to_numpy()).all()):
        raise ValueError("The complete finite LOBO prediction schedule was not produced")
    atomic_csv(predictions, output / "OUTER_TEST_PREDICTIONS.csv")
    atomic_csv(benchmark, output / "STATISTICAL_BENCHMARK_PREDICTIONS.csv")
    atomic_csv(alignment, output / "SCORING_ALIGNMENT.csv")
    print(f"Scored {len(index)} checkpoints on {predictions.bearing_id.nunique()} bearings, "
          f"with {len(alignment)} matched fold–seed pairs.", flush=True)


def history_alignment(output, predictions, study):
    config_path = HISTORICAL / "run_config.json"
    path = HISTORICAL / "predictions_common_range.csv"
    saved = output / "HISTORICAL_MATCHED_PREDICTIONS.csv"
    evidence_path = output / "HISTORICAL_ALIGNMENT.json"
    current = predictions.loc[predictions.dataset_source.eq("XJTU-SY")].copy()
    status = {
        "current_xjtu_rows": len(current), "matched_rows": 0,
        "source_predictions": str(path.relative_to(ROOT)), "source_config": str(config_path.relative_to(ROOT)),
    }

    def unavailable(reason):
        status.update(status="unavailable", reason=reason)
        atomic_csv(pd.DataFrame(columns=[*HISTORICAL_KEYS, "rul_minutes", "historical_prediction_minutes",
                                          "current_prediction_minutes"]), saved)
        atomic_json(evidence_path, status)
        print(f"Historical comparison unavailable: {reason}", flush=True)

    if not path.is_file() or not config_path.is_file():
        unavailable("Historical common-range predictions or configuration are absent")
        return
    try:
        cfg = load_json(config_path)
        old = pd.read_csv(path, float_precision="round_trip")
        if not {"fold", "model", "seed", "bearing_id", "step", "condition",
                "rul_minutes", "predicted_rul_minutes"} <= set(old) or not {
                    "protocol", "feature_registry_sha256", "folds", "models", "seeds", "common_test_min_step"
                } <= set(cfg):
            raise ValueError("Historical file schema differs from the direct fixed48 baseline")
        numeric_columns = ["step", "rul_minutes", "predicted_rul_minutes"]
        old[numeric_columns] = old[numeric_columns].apply(pd.to_numeric)
        expected_triples = {
            (fold, model, seed, bearing) for fold, split in cfg["folds"].items()
            for model in cfg["models"] for seed in cfg["seeds"] for bearing in split["test"]
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        unavailable(str(exc))
        return
    raw_steps = old.step.to_numpy()
    observed = set(old[["fold", "model", "seed", "bearing_id"]].itertuples(index=False, name=None))
    if (cfg["protocol"] != "fixed48_v1_direct_rul_final"
            or cfg["feature_registry_sha256"] != study.plan["feature_registry_sha256"]
            or tuple(cfg["seeds"]) != tuple(study.seeds) or not observed <= expected_triples
            or not np.isfinite(old[numeric_columns].to_numpy(dtype=float)).all()
            or not (raw_steps == raw_steps.astype(int)).all() or (raw_steps < cfg["common_test_min_step"]).any()
            or old.duplicated(["model", "seed", "bearing_id", "step"]).any()):
        unavailable("Historical rows are invalid, duplicated or inconsistent with the saved XJTU-SY protocol")
        return
    old["bearing_id"] = "XJTU-SY:" + old.bearing_id
    old["elapsed_seconds"] = old.step.astype(int) * 60
    old = old.rename(columns={"fold": "historical_fold", "condition": "historical_condition",
                              "rul_minutes": "historical_rul_minutes",
                              "predicted_rul_minutes": "historical_prediction_minutes"})
    paired = current.rename(columns={"predicted_rul_minutes": "current_prediction_minutes"}).merge(
        old[[*HISTORICAL_KEYS, "historical_fold", "historical_condition", "historical_rul_minutes",
             "historical_prediction_minutes"]], on=HISTORICAL_KEYS, validate="one_to_one",
    )
    match = paired.historical_condition.eq(paired.condition) & np.isclose(
        paired.historical_rul_minutes, paired.rul_minutes, rtol=0, atol=1e-8,
    )
    valid = paired.loc[match]
    status.update(
        status="complete" if len(valid) == len(current) == len(old) else ("partial" if len(valid) else "unavailable"),
        source_predictions_sha256=sha256_file(path), source_config_sha256=sha256_file(config_path),
        historical_rows=len(old), matching_keys=len(paired), matched_rows=len(valid),
        historical_unmatched_keys=len(old) - len(paired), current_unmatched_keys=len(current) - len(paired),
        conflicting_truth_or_condition=int((~match).sum()), matched_bearings=valid.bearing_id.nunique(),
    )
    atomic_csv(valid, saved)
    atomic_json(evidence_path, status)
    print(f"Historical alignment retained {len(valid):,} rows across {status['matched_bearings']} XJTU-SY bearings.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions-only", action="store_true", help="Run the frozen outer replay and alignment")
    mode.add_argument("--metrics-only", action="store_true", help="Regenerate all metrics and plots from saved predictions")
    args = parser.parse_args()
    with writer_lock(args.output):
        study, index = load_frozen(args.output)
        if not args.metrics_only:
            evaluate(args.output, study, index)
            predictions = pd.read_csv(args.output / "OUTER_TEST_PREDICTIONS.csv", float_precision="round_trip")
            history_alignment(args.output, predictions, study)
        if not args.predictions_only:
            from experiments.final_evaluation.summarize_results import summarize
            summarize(args.output, study, index)


if __name__ == "__main__":
    main()
