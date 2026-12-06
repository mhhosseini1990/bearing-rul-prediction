"""Screen and confirm matched optimization runs with four training samplers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.optimization.compare_datasets import (
    DEFAULT_SAMPLER_REVISIONS, KEY, OUTPUT as PHASE6, ROOT, Pilots, load_json, save_job, write_json,
)
from experiments.initial_training.run_training import sha256_file
from experiments.provenance import SAMPLING_STRATEGIES, STEP_TRAINER, historical_source_sha256
from bearing_rul.data.lobo_preprocessing import Windows, make_windows
from bearing_rul.training.pilot_training import MODELS, lifetime_baseline, prediction_frame, score
from bearing_rul.training.step_training import fit_steps, validate
from bearing_rul.training.sampling_strategies import STRATEGIES, fit_probabilities

OUTPUT = PHASE6.parent / "phase_7"
SETTINGS = ROOT / "configs/experiments/phase7_sampling_strategies.json"
RECOMMENDATIONS = PHASE6 / "RECOMMENDED_CONFIGURATIONS.json"
METRIC = "validation_macro_mae_minutes"
_DATA = None


class Study:
    def __init__(self):
        self.pilots = Pilots()
        self.settings = load_json(SETTINGS)
        recommendation = load_json(RECOMMENDATIONS)
        self.configs = {row["model"]: row["settings"] for row in recommendation["recommendations"]}
        self.treatment = self.settings["treatment"]
        if any(row["treatment"] != self.treatment for row in recommendation["recommendations"]):
            raise ValueError("Phase 7 treatment and selected model configurations differ")
        self.minute = self.settings["minimum_scoring_minute"]
        self.seeds = self.settings["seeds"]
        maximum = self.settings["maximum_steps"]
        interval = self.settings["evaluation_steps"]
        if maximum % interval or self.minute != recommendation["minimum_scoring_minute"]:
            raise ValueError("Phase 7 budget or validation scoring is incompatible with Phase 6")
        self.budget = {"evaluation_steps": interval, "minimum_steps": maximum,
                       "maximum_steps": maximum, "patience_intervals": maximum // interval}
        self.implementation = {
            path: historical_source_sha256(path) for path in (STEP_TRAINER, SAMPLING_STRATEGIES)
        }

    @lru_cache(maxsize=4)
    def prepared(self, fold, model):
        length = self.configs[model]["sequence_length"]
        train, val, scaler, scale = self.pilots.prepared(fold, self.treatment, length, self.minute)
        metadata = self.pilots.folds[fold]
        frame = self.pilots.frames[self.treatment]
        reserved = frame.loc[frame.bearing_id.isin(metadata["reserved_validation"])]
        secondary = make_windows(reserved, length, scaler)
        scoring = secondary.trace.elapsed_seconds.ge(self.minute * 60).to_numpy()
        secondary = Windows(secondary.inputs[scoring], secondary.rul_minutes[scoring],
                            secondary.trace.loc[scoring].reset_index(drop=True), ())
        if set(secondary.trace.bearing_id) != set(metadata["reserved_validation"]):
            raise ValueError(f"{fold}: incomplete PRONOSTIA validation coverage")
        if set(train.trace.bearing_id) & set([*metadata["validation"], *metadata["reserved_validation"],
                                             metadata["outer_test"]]):
            raise ValueError(f"{fold}: held-out bearing entered sampling")
        distributions, edges, groups = fit_probabilities(train.trace.bearing_id, train.rul_minutes, self.settings)
        return train, val, secondary, scaler, scale, distributions, edges, groups

    def metadata(self, fold, model, strategy, seed):
        return {
            "fold": fold, "model": model, "strategy": strategy, "seed": seed,
            "settings": dict(self.configs[model], seed=seed), "treatment": self.treatment,
            "budget": self.budget, "minimum_scoring_minute": self.minute,
            "provenance": self.pilots.provenance, "pilot": self.pilots.folds[fold],
            "sampling_settings": self.settings, "implementation_sha256": self.implementation,
            "phase6_config_sha256": sha256_file(RECOMMENDATIONS), "torch_version": str(torch.__version__),
        }


def directory(output, fold, model, strategy, seed):
    return output / "runs" / model / strategy / fold / f"seed_{seed}"


def scoring_predictions(primary, secondary):
    return pd.concat([
        primary.assign(dataset_source="XJTU-SY", evaluation_role="checkpoint_selection"),
        secondary.assign(dataset_source="PRONOSTIA", evaluation_role="secondary_validation"),
    ], ignore_index=True)


def score_sources(predictions):
    return pd.concat([
        score(rows).assign(dataset_source=source, evaluation_role=role)
        for (source, role), rows in predictions.groupby(["dataset_source", "evaluation_role"])
    ], ignore_index=True)


def save_run(destination, study, fold, model_name, strategy, seed):
    train, val, secondary, scaler, scale, distributions, cuts, groups = study.prepared(fold, model_name)
    meta = study.metadata(fold, model_name, strategy, seed)
    config = meta["settings"]
    probabilities = distributions[strategy]
    draws = np.zeros((2, len(train.inputs)), dtype=np.int64)
    state, primary, curve, per_epoch, bearing_exposure, metrics = fit_steps(
        train, val, scale, model_name, config, study.budget,
        weights=None if strategy == "A" else probabilities, window_draws=draws,
    )
    model = MODELS[model_name](
        train.inputs.shape[-1], config["hidden_size"], config["num_layers"], config["output_activation"],
    )
    model.load_state_dict(state)
    second_predictions, _, _ = validate(model, secondary.loader(scale, 128), scale, config)
    predictions = scoring_predictions(primary, prediction_frame(secondary, second_predictions))
    per_bearing = score_sources(predictions)
    high = primary.loc[primary.rul_minutes.ge(study.settings["high_rul_minutes"])]
    high_bias = float((high.predicted_rul_minutes - high.rul_minutes).mean()) if len(high) else None
    identity = {"model": model_name, "strategy": strategy, "fold": fold, "seed": seed}
    meta["fitted_rul_cut_points_minutes"] = cuts.tolist()
    write_json(destination / "job.json", meta)
    write_json(destination / "summary.json", {**identity, **metrics, "high_rul_bias_minutes": high_bias})
    curve.to_csv(destination / "history.csv", index=False)
    per_epoch.to_csv(destination / "per_interval_validation.csv", index=False)
    bearing_exposure.to_csv(destination / "training_exposure.csv", index=False)
    predictions.to_csv(destination / "validation_predictions.csv", index=False)
    per_bearing.to_csv(destination / "per_bearing_validation.csv", index=False)
    train.trace[["bearing_id", "dataset_source", "elapsed_seconds", "rul_minutes"]].assign(
        rul_training_group=groups, probability=probabilities,
        draws_at_checkpoint=draws[1], draws_at_budget=draws[0],
    ).to_csv(destination / "window_sampling.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    torch.save({
        "state_dict": state, "settings": config, "identity": identity, "best_step": metrics["best_step"],
        "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
        "target_scale_minutes": scale, "data_provenance": study.pilots.provenance,
        "fitted_rul_cut_points_minutes": cuts.tolist(),
    }, destination / "checkpoint.pt")
    print(f"{model_name} {strategy} {fold} seed {seed}: {metrics[METRIC]:.2f} min "
          f"at {metrics['best_step']} / {metrics['steps_run']} steps", flush=True)


def worker(task):
    global _DATA
    if _DATA is None:
        _DATA = Study()
    output, fold, model, strategy, seed = task
    destination = directory(output, fold, model, strategy, seed)
    save_job(destination, save_run, _DATA, fold, model, strategy, seed)
    previous = load_json(destination / "job.json")
    previous.pop("fitted_rul_cut_points_minutes")
    expected = _DATA.metadata(fold, model, strategy, seed)
    trainer = STEP_TRAINER
    if {previous["implementation_sha256"][trainer], expected["implementation_sha256"][trainer]} <= (
        DEFAULT_SAMPLER_REVISIONS
    ):
        expected["implementation_sha256"][trainer] = previous["implementation_sha256"][trainer]
    if previous != expected:
        raise ValueError(f"Existing job uses a different sampling protocol: {destination}")
    return load_json(destination / "summary.json")


def rank_screen(screen, study):
    choices = {}
    for model, rows in screen.groupby("model"):
        ranking = rows.groupby("strategy")[METRIC].mean().sort_values(kind="stable")
        best = ranking.drop("A").index[0]
        # A near-tie is worth a confirmation when the average is within the planned effect size.
        eligible = ranking[best] <= ranking["A"] * (1 + study.settings["confirmation_min_relative_mae_gain"])
        choices[model] = best if eligible else "A"
    return choices


def benchmark(study, output):
    predictions, bearings = [], []
    for fold in study.pilots.folds:
        train, val, secondary, _, _, _, _, _ = study.prepared(fold, "lstm")
        _, gru_val, gru_secondary, _, _, _, _, _ = study.prepared(fold, "gru")
        pd.testing.assert_frame_equal(val.trace[KEY], gru_val.trace[KEY])
        pd.testing.assert_frame_equal(secondary.trace[KEY], gru_secondary.trace[KEY])
        frame = study.pilots.frames[study.treatment]
        train_rows = frame[frame.bearing_id.isin(train.trace.bearing_id)]
        result = scoring_predictions(lifetime_baseline(train_rows, val), lifetime_baseline(train_rows, secondary))
        predictions.append(result.assign(model="lifetime_baseline", strategy="statistical", fold=fold))
        bearings.append(score_sources(result).assign(model="lifetime_baseline", strategy="statistical", fold=fold))
    pd.concat(predictions, ignore_index=True).to_csv(output / "STATISTICAL_BENCHMARK_PREDICTIONS.csv", index=False)
    pd.concat(bearings, ignore_index=True).to_csv(output / "STATISTICAL_BENCHMARK_RESULTS.csv", index=False)


def run(output, workers, screen_only):
    study = Study()
    output.mkdir(parents=True, exist_ok=True)
    screening = [
        (output, fold, model, strategy, study.seeds[0])
        for fold in study.pilots.folds for model in study.configs for strategy in STRATEGIES
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        screen = pd.DataFrame(list(executor.map(worker, screening))).assign(experiment_stage="screen")
        choices = rank_screen(screen, study)
        screen.to_csv(output / "SCREENING_RESULTS.csv", index=False)
        if screen_only:
            return
        confirmation = [
            (output, fold, model, strategy, seed)
            for fold in study.pilots.folds for model, candidate in choices.items()
            for strategy in dict.fromkeys(("A", candidate)) for seed in study.seeds[1:]
        ]
        confirmed = pd.DataFrame(list(executor.map(worker, confirmation))).assign(experiment_stage="confirmation")
    combined = pd.concat([screen, confirmed], ignore_index=True)
    combined["confirmation_candidate"] = combined.model.map(choices)
    combined.to_csv(output / "SAMPLING_STRATEGY_COMPARISON.csv", index=False)
    benchmark(study, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.workers, args.screen_only)
