"""Reproduce the fixed-step B/C comparison for all three Phase 5 seeds and folds."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.initial_training.run_training import (
    BASELINE, INTEGRATED, OUTPUT as PHASE5, ROOT, KEY, MODELS, load_json, load_pilots,
    prepare_treatment, save_job, write_json,
)
from experiments.provenance import STEP_TRAINER, historical_source_sha256
from bearing_rul.data.lobo_preprocessing import Windows
from bearing_rul.training.step_training import fit_steps
from bearing_rul.training.pilot_training import score

OUTPUT = PHASE5.parent / "phase_6"
SETTINGS = ROOT / "configs/experiments/phase6_controlled_optimization.json"
# These revisions use the same default sampler. Phase 7 verifies saved Phase 6
# histories against the prefix of its bearing-balanced runs.
DEFAULT_SAMPLER_REVISIONS = {
    "869e5c9cd3b82afed02b5aa2a231232be95f10f9206fe39c43ca38c94d5995cf",
    "000dbda2dd3826e453cd97a809fa720e68ba91978749702a25bb34eefb47ed99",
    "3c88d42f06706a6528bb715bbabf7d8b74f4dcc8771bc686f57294af6275c8e9",
}


class Pilots:
    def __init__(self):
        run = load_json(PHASE5 / "RUN_CONFIG.json")
        self.reference = dict(run["settings"], beta=1.0, scheduler=None)
        self.settings = load_json(SETTINGS)
        torch.set_num_threads(self.reference["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        self.folds, self.frames, self.provenance = load_pilots(BASELINE, INTEGRATED, self.reference)
        if self.folds != run["pilot_folds"] or self.provenance != run["provenance"]:
            raise ValueError("Phase 5 reference provenance differs")
        self.implementation = historical_source_sha256(STEP_TRAINER)

    @lru_cache(maxsize=4)
    def prepared(self, fold, treatment, length, scoring_minute):
        _, train, val, scaler, scale = prepare_treatment(
            self.frames[treatment], self.folds[fold], treatment, {"sequence_length": length},
        )
        selected = val.trace.elapsed_seconds.to_numpy() >= scoring_minute * 60
        if not selected.any():
            raise ValueError(f"{fold} has no windows after common scoring minute")
        val = Windows(val.inputs[selected], val.rul_minutes[selected], val.trace.loc[selected].reset_index(drop=True), ())
        return train, val, scaler, scale

    def budget(self, matched):
        interval = self.settings["reference_steps_per_interval"]
        maximum = self.settings["matched_intervals" if matched else "search_maximum_intervals"]
        minimum = maximum if matched else self.settings["search_minimum_intervals"]
        return {
            "evaluation_steps": interval, "minimum_steps": interval * minimum,
            "maximum_steps": interval * maximum, "patience_intervals": self.settings["search_patience_intervals"],
        }

    def fit(self, scores, identity, config, budget, minute):
        fold, treatment, name = (identity[key] for key in ("fold", "treatment", "model"))
        directory = scores.joinpath(
            identity["candidate"], fold, treatment, name, f"seed_{config['seed']}",
        )
        metadata = {
            "identity": identity, "settings": config, "budget": budget, "scoring_minute": minute,
            "pilot": self.folds[fold], "data_provenance": self.provenance,
            "trainer_sha256": self.implementation, "torch_version": str(torch.__version__),
        }
        data = self.prepared(fold, treatment, config["sequence_length"], minute)
        save_job(directory, save_training, data, metadata)
        recorded = load_json(directory / "job.json")
        if {recorded["trainer_sha256"], self.implementation} <= DEFAULT_SAMPLER_REVISIONS:
            metadata["trainer_sha256"] = recorded["trainer_sha256"]
        if recorded != metadata:
            raise ValueError(f"Cached run has different settings or provenance: {directory}")
        return load_json(directory / "summary.json")


def save_training(directory, prepared, metadata):
    train, val, scaler, scale = prepared
    identity, config = metadata["identity"], metadata["settings"]
    state, predictions, history, per_epoch, exposure, summary = fit_steps(
        train, val, scale, identity["model"], config, metadata["budget"],
    )
    write_json(directory / "job.json", metadata)
    summary.update(
        **identity, seed=config["seed"], batch_size=config["batch_size"], best_step=int(summary["best_step"]),
        sequence_length=config["sequence_length"], hidden_size=config["hidden_size"],
        initial_learning_rate=config["learning_rate"], scheduler=config["scheduler"] is not None,
        output_activation=config["output_activation"], beta=config["beta"],
    )
    write_json(directory / "summary.json", summary)
    history.to_csv(directory / "history.csv", index=False)
    per_epoch.to_csv(directory / "per_interval_validation.csv", index=False)
    predictions.to_csv(directory / "validation_predictions.csv", index=False)
    score(predictions).to_csv(directory / "per_bearing_validation.csv", index=False)
    exposure.to_csv(directory / "training_exposure.csv", index=False)
    torch.save({
        "state_dict": state, "settings": config, "identity": identity, "best_step": summary["best_step"],
        "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
        "target_scale_minutes": scale, "data_provenance": metadata["data_provenance"],
    }, directory / "checkpoint.pt")
    print(f"{identity['candidate']} {identity['fold']} {identity['treatment']} {identity['model']} "
          f"seed {config['seed']} MAE {summary['validation_macro_mae_minutes']:.2f} min "
          f"at {summary['best_step']} / {summary['steps_run']} steps", flush=True)


def run_matched(pilots, output):
    minute = pilots.reference["sequence_length"] - 1
    budget = pilots.budget(matched=True)
    summaries = []
    for fold in pilots.folds:
        train_b, val_b, _, _ = pilots.prepared(fold, "B", pilots.reference["sequence_length"], minute)
        train_c, val_c, _, _ = pilots.prepared(fold, "C", pilots.reference["sequence_length"], minute)
        pd.testing.assert_frame_equal(val_b.trace[KEY], val_c.trace[KEY])
        xjtu = train_c.trace.bearing_id.str.startswith("XJTU-SY:")
        pd.testing.assert_frame_equal(train_b.trace[KEY], train_c.trace.loc[xjtu, KEY].reset_index(drop=True))
        for model in MODELS:
            for seed in pilots.settings["seeds"]:
                for treatment in ("B", "C"):
                    identity = {"candidate": "matched_reference", "fold": fold, "treatment": treatment, "model": model}
                    settings = dict(pilots.reference, seed=seed)
                    result = pilots.fit(output / "runs", identity, settings, budget, minute)
                    if result["steps_run"] != budget["maximum_steps"]:
                        raise RuntimeError(f"Unmatched step budget: {identity}")
                    summaries.append(result)
    summary = pd.DataFrame(summaries)
    keys = ["fold", "model", "seed"]
    paired_cols = [
        "validation_macro_mae_minutes", "last_validation_mae_minutes", "validation_bias_minutes",
        "best_step", "steps_run", "samples_drawn_total", "effective_epochs_total", "runtime_seconds",
        "training_windows", "validation_windows",
    ]
    paired = summary.pivot(index=keys, columns="treatment", values=paired_cols)
    for column in ("steps_run", "samples_drawn_total", "validation_windows"):
        np.testing.assert_array_equal(paired[column]["B"], paired[column]["C"])
    paired.columns = [f"{treatment}_{metric}" for metric, treatment in paired.columns]
    for endpoint in ("validation_macro_mae_minutes", "last_validation_mae_minutes"):
        paired[f"C_minus_B_{endpoint}"] = paired[f"C_{endpoint}"] - paired[f"B_{endpoint}"]
    summary.to_csv(output / "MATCHED_DATASET_RUNS.csv", index=False)
    paired.reset_index().to_csv(output / "MATCHED_DATASET_COMPARISON.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run_matched(Pilots(), args.output)
