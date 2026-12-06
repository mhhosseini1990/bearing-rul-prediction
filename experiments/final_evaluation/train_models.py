"""Train and verify all fixed Phase 8 fold/model/seed checkpoints without outer scoring."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
import traceback

import numpy as np
import pandas as pd
import sklearn
import torch

from experiments.initial_training.run_training import INTEGRATED, ROOT, KEY, load_json, sha256_file, write_json
from experiments.provenance import PILOT_TRAINER, STEP_TRAINER, historical_source_sha256
from bearing_rul.data.lobo import verify_lobo
from bearing_rul.data.lobo_preprocessing import Windows, fit_feature_scaler, fit_target_scale, make_windows
from bearing_rul.features.fixed_features import FEATURE_NAMES, FEATURE_SET_SHA256
from bearing_rul.training.pilot_training import MODELS, score
from bearing_rul.training.step_training import fit_steps, validate

OUTPUT = ROOT / "outputs/phase_8"
PHASE6 = ROOT / "outputs/phase_6/RECOMMENDED_CONFIGURATIONS.json"
PHASE7 = ROOT / "outputs/phase_7/FINAL_TRAINING_PROTOCOL.json"
MINUTE_RTOL = 1e-6
MINUTE_ATOL = 1e-4
ARTIFACTS = ("checkpoint.pt", "scalers.json", "history.csv", "per_interval_validation.csv",
             "validation_predictions.csv", "per_bearing_validation.csv", "training_exposure.csv", "summary.json")
IMPLEMENTATION = (
    STEP_TRAINER, PILOT_TRAINER,
    "src/bearing_rul/data/lobo_preprocessing.py", "src/bearing_rul/data/window_sampling.py",
    "src/bearing_rul/models/lstm.py", "src/bearing_rul/models/gru.py",
)
_WORKER = None


def canonical_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            temp.replace(path)
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * (attempt + 1))
        else:
            return


@contextmanager
def writer_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def scoring_windows(rows, length, scaler, start_minute):
    """Build causal windows and retain the common elapsed-minute scoring suffix."""
    windows = make_windows(rows, length, scaler)
    if windows.short_bearings or not len(windows.inputs):
        raise ValueError(f"No causal windows for one or more scoring bearings: {windows.short_bearings}")
    mask = windows.trace.elapsed_seconds.ge(start_minute * 60).to_numpy()
    scored = Windows(windows.inputs[mask], windows.rul_minutes[mask],
                     windows.trace.loc[mask].reset_index(drop=True), ())
    if set(scored.trace.bearing_id) != set(rows.bearing_id):
        raise ValueError("Common scoring timestamps leave a bearing without any valid observations")
    return scored


class FinalStudy:
    def __init__(self):
        protocol = load_json(PHASE7)
        recommendations = load_json(PHASE6)
        lobo_path = ROOT / protocol["immutable_lobo_config"].replace("\\", "/")
        lo = load_json(lobo_path)
        sampling_ref = protocol["fold_local_selection"]
        sampling_path = ROOT / sampling_ref["sampling_config_path"].replace("\\", "/")
        fixed_steps = load_json(sampling_path)
        meta = load_json(INTEGRATED / "dataset.json")
        matrix = INTEGRATED / meta["matrix"]
        matrix_hash = sha256_file(matrix)
        if (sha256_file(lobo_path) != protocol["lobo_sha256"]
                or sha256_file(sampling_path) != sampling_ref["sampling_config_sha256"]
                or not matrix_hash == protocol["integrated_matrix_sha256"] == lo["matrix_sha256"] == meta["matrix_sha256"]
                or not FEATURE_SET_SHA256 == lo["feature_registry_sha256"] == protocol["feature_registry_sha256"]
                == meta["feature_registry_sha256"]
                or meta["feature_names"] != list(FEATURE_NAMES) or meta["input_samples"] != 2560
                or meta["sequence_step_seconds"] != 60 or not meta["rul_unit"] == protocol["rul_unit"] == "minutes"):
            raise ValueError("Frozen LOBO, integrated data or Phase 7 configuration failed provenance verification")
        self.folds = lo["folds"]
        ids = {row["bearing_id"] for row in lo["bearings"]}
        self.frame = pd.read_csv(matrix, float_precision="round_trip").sort_values(
            ["bearing_id", "elapsed_seconds"], ignore_index=True,
        )
        verify_lobo(self.folds, ids)
        if (len(ids) != 21 or len(self.folds) != 21 or set(self.frame.bearing_id) != ids
                or tuple(self.frame.columns[-len(FEATURE_NAMES):]) != FEATURE_NAMES):
            raise ValueError("Expected the frozen 21 bearings, 21 folds and ordered fixed48 features")
        self.settings = {item["model"]: item["settings"] for item in recommendations["recommendations"]}
        if (
            set(self.settings) != set(MODELS)
            or any(item["treatment"] != protocol["treatment"] for item in recommendations["recommendations"])
            or sampling_ref["phase7_pilot_results"] != {model: "A" for model in MODELS}
            or any(cfg["optimizer"] != "AdamW" or cfg["loss"] != "Smooth L1"
                   or cfg["output_activation"] != "softplus" or cfg["num_layers"] != 1
                   or cfg["training_sampler"] != "equal bearing probability, with replacement in full batches"
                   or cfg["sequence_length"] not in lo["sequence_lengths"] for cfg in self.settings.values())
        ):
            raise ValueError("Saved configuration does not match the fixed Phase 8 model or Strategy A contract")
        self.seeds = protocol["seeds"]
        self.minute = protocol["evaluation_start_elapsed_minute"]
        interval = fixed_steps["evaluation_steps"]
        maximum = fixed_steps["maximum_steps"]
        if (self.seeds != lo["seeds"] or self.seeds != fixed_steps["seeds"]
                or self.minute != fixed_steps["minimum_scoring_minute"]
                or self.minute != recommendations["minimum_scoring_minute"]
                or interval != recommendations["budget"]["evaluation_steps"]
                or maximum != recommendations["budget"]["maximum_steps"] or maximum % interval):
            raise ValueError("Phase 6/7 sources disagree on scoring timestamps, seed set or fixed step budget")
        self.budget = {"evaluation_steps": interval, "minimum_steps": maximum,
                       "maximum_steps": maximum, "patience_intervals": maximum // interval}
        self.impl_hashes = {path: historical_source_sha256(path) for path in IMPLEMENTATION}
        self.plan = {
            "schema": 1, "dataset_sha256": matrix_hash, "lobo_sha256": protocol["lobo_sha256"],
            "integrated_matrix": str(matrix.relative_to(ROOT)), "lobo_config": str(lobo_path.relative_to(ROOT)),
            "phase6_recommendations_sha256": sha256_file(PHASE6), "phase7_protocol_sha256": sha256_file(PHASE7),
            "sampling_config_sha256": sampling_ref["sampling_config_sha256"],
            "feature_registry_sha256": FEATURE_SET_SHA256, "feature_names": list(FEATURE_NAMES),
            "folds": self.folds, "models": self.settings, "seeds": self.seeds, "sampler": "A",
            "rul_unit": "minutes", "minimum_scoring_minute": self.minute, "budget": self.budget,
            "checkpoint_metric": "Lowest equal-bearing validation MAE, earliest tied step",
            "inner_candidate_runs": 0, "selection_policy": "Phase 8 fixes Strategy A and the two saved presets. "
                                "Select checkpoints within each fold using its two validation bearings.",
            "evaluation_status": "validation_only", "implementation_sha256": self.impl_hashes,
            "checkpoint_replay_tolerance": {"absolute_minutes": MINUTE_ATOL, "relative": MINUTE_RTOL},
            "software": {"torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__,
                         "scikit_learn": sklearn.__version__},
        }
        self.plan_hash = canonical_hash(self.plan)
        self.jobs = [(fold, name, seed) for fold in sorted(self.folds) for name in sorted(MODELS)
                     for seed in self.seeds]
        if len(self.jobs) != protocol["planned_final_evaluations"] or len(self.jobs) != 126:
            raise ValueError("Expected 126 fold/model/seed runs")

    def rows(self, fold, role):
        return self.frame.loc[self.frame.bearing_id.isin(self.folds[fold][role])]

    @lru_cache(maxsize=2)
    def prepared(self, fold, model):
        train_rows = self.rows(fold, "train")
        val_rows = self.rows(fold, "val")
        scaler = fit_feature_scaler(train_rows)
        length = self.settings[model]["sequence_length"]
        train = make_windows(train_rows, length, scaler)
        val = scoring_windows(val_rows, length, scaler, self.minute)
        if (train.short_bearings or set(train.trace.bearing_id) != set(self.folds[fold]["train"])
                or set(val.trace.bearing_id) != set(self.folds[fold]["val"])):
            raise ValueError(f"{fold}/{model}: train or validation window membership differs from the frozen fold")
        scaler_values = {
            "feature_names": list(FEATURE_NAMES), "feature_mean": scaler.mean_.tolist(),
            "feature_scale": scaler.scale_.tolist(), "target_scale_minutes": fit_target_scale(train),
            "train_rows": len(train_rows), "train_windows": len(train.inputs),
            "training_lifetimes_minutes": {
                bearing: float(seconds / 60) for bearing, seconds in
                train_rows.groupby("bearing_id").failure_elapsed_seconds.first().items()
            },
        }
        return train, val, scaler, scaler_values

    def identity(self, job):
        fold, model, seed = job
        configuration = dict(self.settings[model], seed=seed)
        return {
            "fold": fold, "model": model, "seed": seed, "settings": configuration,
            "settings_sha256": canonical_hash(configuration), "fold_sha256": canonical_hash(self.folds[fold]),
            "plan_sha256": self.plan_hash, "dataset_sha256": self.plan["dataset_sha256"],
            "feature_registry_sha256": FEATURE_SET_SHA256, "sampler": "A",
            "training_bearings": self.folds[fold]["train"], "validation_bearings": self.folds[fold]["val"],
            "reserved_outer_bearing": self.folds[fold]["test"][0], "minimum_scoring_minute": self.minute,
        }


def job_dir(output, job):
    fold, model, seed = job
    return output / "runs" / fold / model / f"seed_{seed}"


def verify_checkpoint(path, study, identity, device, compare_hashes):
    fold, name, seed = (identity[key] for key in ("fold", "model", "seed"))
    metadata = load_json(path / "job.json")
    if metadata["identity"] != identity:
        raise ValueError("Cached run identity, settings, fold or dataset hash differs")
    hashes = {name: sha256_file(path / name) for name in ARTIFACTS}
    if compare_hashes and load_json(path / "verification.json")["artifact_sha256"] != hashes:
        raise ValueError("Completed run artifact SHA-256 differs from its stored verification")
    _, expected, scaler, expected_scalers = study.prepared(fold, name)
    saved = load_json(path / "scalers.json")
    if saved != expected_scalers:
        raise ValueError("Checkpoint scales or training-bearing lifetimes differ from training-only data")
    checkpoint = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
    summary = load_json(path / "summary.json")
    if (checkpoint["identity"] != identity or checkpoint["scalers"] != saved
            or checkpoint["best_step"] != summary["best_step"]):
        raise ValueError("Checkpoint seed, fold, settings, scaler or selected step differs")
    config = identity["settings"]
    model = MODELS[name](len(FEATURE_NAMES), config["hidden_size"], config["num_layers"],
                         config["output_activation"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    scaler.mean_ = np.asarray(saved["feature_mean"])
    scaler.scale_ = np.asarray(saved["feature_scale"])
    validation = scoring_windows(study.rows(fold, "val"), config["sequence_length"], scaler, study.minute)
    pd.testing.assert_frame_equal(expected.trace[KEY], validation.trace[KEY])
    scale = saved["target_scale_minutes"]
    replay, _, _ = validate(model, validation.loader(scale, 128), scale, config)
    predictions = pd.read_csv(path / "validation_predictions.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(predictions[KEY], validation.trace[KEY], atol=1e-10, rtol=0)
    if set(predictions.bearing_id) != set(identity["validation_bearings"]) or not np.isfinite(replay).all():
        raise ValueError("Replay scored unexpected bearings or returned non-finite RUL")
    np.testing.assert_allclose(replay, predictions.predicted_rul_minutes, atol=MINUTE_ATOL, rtol=MINUTE_RTOL)
    history = pd.read_csv(path / "history.csv", float_precision="round_trip")
    interval = study.budget["evaluation_steps"]
    maximum = study.budget["maximum_steps"]
    np.testing.assert_array_equal(history.step, np.arange(interval, maximum + 1, interval))
    if (not np.isfinite(history.select_dtypes("number").to_numpy()).all()
            or int(history.loc[history.validation_macro_mae_minutes.idxmin(), "step"]) != summary["best_step"]
            or summary["steps_run"] != maximum
            or summary["samples_drawn_total"] != maximum * config["batch_size"]):
        raise ValueError("Invalid history, update count or validation checkpoint selection")
    per_bearing = score(predictions)
    pd.testing.assert_frame_equal(
        per_bearing, pd.read_csv(path / "per_bearing_validation.csv", float_precision="round_trip"),
        rtol=1e-8, atol=1e-8,
    )
    np.testing.assert_allclose(
        [per_bearing.mae_minutes.mean(), per_bearing.rmse_minutes.mean()],
        [summary["validation_macro_mae_minutes"], summary["validation_macro_rmse_minutes"]],
        rtol=1e-8, atol=1e-8,
    )
    summary_keys = ("validation_macro_mae_minutes", "validation_macro_rmse_minutes", "best_step", "steps_run",
                    "runtime_seconds", "training_windows", "validation_windows", "samples_drawn_total")
    return {
        "fold": fold, "model": name, "seed": seed, "status": "passed",
        "scored_bearings": len(per_bearing), "maximum_absolute_difference_minutes": float(
            np.max(np.abs(replay - predictions.predicted_rul_minutes.to_numpy()))
        ),
        **{key: summary[key] for key in summary_keys},
        "verified_device": str(device), "artifact_sha256": hashes,
    }


def train_job(path, study, identity, device, threads):
    fold, name, seed = (identity[key] for key in ("fold", "model", "seed"))
    train, val, _, scaler = study.prepared(fold, name)
    state, predictions, history, per_interval, exposure, summary = fit_steps(
        train, val, scaler["target_scale_minutes"], name, identity["settings"], study.budget, device=device,
    )
    write_json(path / "job.json", {"identity": identity, "device": device, "worker_cpu_threads": threads})
    write_json(path / "scalers.json", scaler)
    write_json(path / "summary.json", {**summary, "fold": fold, "model": name, "seed": seed})
    history.to_csv(path / "history.csv", index=False)
    per_interval.to_csv(path / "per_interval_validation.csv", index=False)
    exposure.to_csv(path / "training_exposure.csv", index=False)
    predictions.to_csv(path / "validation_predictions.csv", index=False)
    score(predictions).to_csv(path / "per_bearing_validation.csv", index=False)
    torch.save({
        "identity": identity, "scalers": scaler, "best_step": summary["best_step"],
        "model_state_dict": {key: value.detach().cpu() for key, value in state.items()},
    }, path / "checkpoint.pt")


def worker(task):
    global _WORKER
    output, job, device, threads, verify_only = task
    if _WORKER is None:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        _WORKER = FinalStudy()
    dest = job_dir(output, job)
    identity = _WORKER.identity(job)
    if dest.exists():
        return verify_checkpoint(dest, _WORKER, identity, device, compare_hashes=True), True
    if verify_only:
        raise FileNotFoundError(f"Checkpoint has not completed: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase8-", dir=dest.parent) as temp:
        staged = Path(temp) / "job"
        staged.mkdir()
        train_job(staged, _WORKER, identity, device, threads)
        verified = verify_checkpoint(staged, _WORKER, identity, device, compare_hashes=False)
        write_json(staged / "verification.json", verified)
        staged.rename(dest)
    return verified, False


def job_key(job):
    fold, model, seed = job
    return f"{fold}/{model}/{seed}"


def configure(args):
    cuda = torch.cuda.is_available()
    device = ("cuda:0" if cuda else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not cuda:
        raise ValueError("CUDA requested but unavailable in this PyTorch installation")
    cores = min(os.cpu_count() or 1, torch.get_num_threads())
    threads = args.threads if args.threads is not None else (1 if device == "cpu" else 2)
    workers = args.workers if args.workers is not None else (
        1 if device.startswith("cuda") else max(1, min(6, cores // threads))
    )
    if min(workers, threads) < 1:
        raise ValueError("Worker and thread counts must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return device, threads, workers, {
        "device": device, "cuda_available": cuda, "logical_cpus": os.cpu_count(),
        "torch_default_cpu_threads": cores, "worker_cpu_threads": threads, "workers": workers,
        "cuda_device": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
    }


def execute(output, study, args, device, threads, workers, resources):
    config_path = output / "RUN_CONFIG.json"
    expected = {"plan": study.plan, "plan_sha256": study.plan_hash}
    if config_path.exists():
        if load_json(config_path) != expected:
            raise ValueError("Existing output belongs to a different dataset, implementation or configuration")
    else:
        if any(path.name != ".writer.lock" for path in output.iterdir()):
            raise FileExistsError("Use a fresh Phase 8 output directory for a new plan")
        atomic_json(config_path, expected)
    manifest_path = output / "RUN_MANIFEST.json"
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        if manifest["plan_sha256"] != study.plan_hash or set(manifest["jobs"]) != set(map(job_key, study.jobs)):
            raise ValueError("Persistent manifest does not describe the frozen final jobs")
        original = (manifest.get("previous_executions") or [manifest["last_execution"]])[0]
        if (original["device"], original["worker_cpu_threads"]) != (device, threads):
            raise ValueError("Use the original training device and threads when resuming this Phase 8 directory")
    else:
        manifest = {"plan_sha256": study.plan_hash, "jobs": {
            job_key(job): {"fold": job[0], "model": job[1], "seed": job[2], "status": "pending", "attempts": 0}
            for job in study.jobs
        }}
    if "last_execution" in manifest:
        manifest.setdefault("previous_executions", []).append(manifest["last_execution"])
    manifest["last_execution"] = {**resources, "started_utc": now(), "verify_only": args.verify_only}
    records = manifest["jobs"]
    for job in study.jobs:
        record = records[job_key(job)]
        if record["status"] == "running":
            record.update(status="pending")
    atomic_json(manifest_path, manifest)
    pending = iter(job for job in study.jobs if not args.verify_only or job_dir(output, job).is_dir())
    active = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit():
            job = next(pending, None)
            if job is None:
                return
            record = records[job_key(job)]
            record.update(status="running", attempts=record["attempts"] + 1, started_utc=now())
            try:
                active[pool.submit(worker, (output, job, device, threads, args.verify_only))] = job
            except BrokenProcessPool as exc:
                record.update(status="failed", last_error=f"{type(exc).__name__}: {exc}", finished_utc=now())
        for _ in range(workers):
            submit()
        atomic_json(manifest_path, manifest)
        while active:
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in ready:
                job = active.pop(future)
                record = records[job_key(job)]
                try:
                    verified, reused = future.result()
                except Exception as exc:
                    record.update(status="failed", last_error=f"{type(exc).__name__}: {exc}",
                                  error_traceback=traceback.format_exc(), finished_utc=now())
                    print(f"Failed {job_key(job)}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    for field in ("last_error", "error_traceback"):
                        record.pop(field, None)
                    record.update(status="completed", reused=reused, verification=verified, finished_utc=now())
                    record["checkpoint"] = (job_dir(output, job) / "checkpoint.pt").relative_to(output).as_posix()
                atomic_json(manifest_path, manifest)
                completed = sum(value["status"] == "completed" for value in records.values())
                if record["status"] == "completed" and (completed == 1 or completed % 6 == 0):
                    print(f"{completed}/{len(study.jobs)} checkpoints verified", flush=True)
                submit()
            atomic_json(manifest_path, manifest)
    manifest["last_execution"]["finished_utc"] = now()
    atomic_json(manifest_path, manifest)
    export(output, study, records)
    failed = sum(record["status"] == "failed" for record in records.values())
    if failed:
        raise RuntimeError(f"{failed} Phase 8 run(s) failed. See RUN_MANIFEST.json for details.")
    if any(record["status"] != "completed" for record in records.values()):
        raise RuntimeError("The manifest still has pending Phase 8 runs.")


def export(output, study, records):
    ledger, summaries, bearings, replay, all_predictions, aligned = [], [], [], [], [], {}
    for job in study.jobs:
        fold, model, seed = job
        record = records[job_key(job)]
        row = {key: record.get(key) for key in ("fold", "model", "seed", "status", "attempts",
                                               "reused", "checkpoint", "last_error")}
        ledger.append(row)
        if record["status"] != "completed":
            continue
        saved = record["verification"]
        dest = job_dir(output, job)
        terms = {"fold": fold, "model": model, "seed": seed}
        predictions = pd.read_csv(dest / "validation_predictions.csv", float_precision="round_trip")
        if fold in aligned:
            pd.testing.assert_frame_equal(aligned[fold], predictions[KEY])
        else:
            aligned[fold] = predictions[KEY]
        replay.append({**{key: value for key, value in saved.items() if key != "artifact_sha256"},
                       "checkpoint_sha256": saved["artifact_sha256"]["checkpoint.pt"]})
        identity = study.identity(job)
        summaries.append({
            **load_json(dest / "summary.json"), "checkpoint": record["checkpoint"],
            "checkpoint_sha256": saved["artifact_sha256"]["checkpoint.pt"],
            "fold_sha256": identity["fold_sha256"], "settings_sha256": identity["settings_sha256"],
            "dataset_sha256": identity["dataset_sha256"], "plan_sha256": study.plan_hash,
        })
        bearings.append(pd.read_csv(dest / "per_bearing_validation.csv").assign(
            **terms, checkpoint=record["checkpoint"], checkpoint_sha256=saved["artifact_sha256"]["checkpoint.pt"],
            fold_sha256=identity["fold_sha256"], settings_sha256=identity["settings_sha256"],
            plan_sha256=study.plan_hash, best_step=saved["best_step"],
        ))
        all_predictions.append(predictions.assign(**terms))
    pd.DataFrame(ledger).to_csv(output / "RUN_MANIFEST.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "FINAL_TRAINING_RESULTS.csv", index=False)
    pd.DataFrame(replay).to_csv(output / "CHECKPOINT_VERIFICATION.csv", index=False)
    if bearings:
        pd.concat(bearings, ignore_index=True).to_csv(output / "FOLD_LOCAL_SELECTION_LEDGER.csv", index=False)
        pd.concat(all_predictions, ignore_index=True).to_csv(output / "VALIDATION_PREDICTIONS.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0"), default="auto")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    device, threads, workers, resources = configure(args)
    print(f"Phase 8 device {device}, {workers} workers, {threads} CPU thread(s) per worker", flush=True)
    with writer_lock(args.output):
        study = FinalStudy()
        execute(args.output, study, args, device, threads, workers, resources)


if __name__ == "__main__":
    main()
