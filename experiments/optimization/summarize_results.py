"""Verify Phase 6 run artifacts and export evidence for the research report."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from experiments.optimization.compare_datasets import KEY, MODELS, OUTPUT, Pilots, load_json
from bearing_rul.training.step_training import validate

METRIC = "validation_macro_mae_minutes"


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def locate(output, row):
    return output / "runs" / row.candidate / row.fold / row.treatment / row.model / f"seed_{row.seed}"


def verify_artifacts(output, rows, pilots):
    results = []
    for row in rows.itertuples(index=False):
        run = locate(output, row)
        meta = load_json(run / "job.json")
        budget, config = meta["budget"], meta["settings"]
        history = pd.read_csv(run / "history.csv")
        predictions = pd.read_csv(run / "validation_predictions.csv")
        exposure = pd.read_csv(run / "training_exposure.csv")
        train, val, scaler, scale = pilots.prepared(
            row.fold, row.treatment, config["sequence_length"], meta["scoring_minute"],
        )
        pd.testing.assert_frame_equal(predictions[KEY], val.trace[KEY])
        np.testing.assert_array_equal(history.step, np.arange(budget["evaluation_steps"], row.steps_run + 1,
                                                             budget["evaluation_steps"]))
        if (row.best_step != int(history.loc[history[METRIC].idxmin(), "step"])
                or not budget["minimum_steps"] <= row.steps_run <= budget["maximum_steps"]
                or not np.isfinite(history.select_dtypes("number").to_numpy()).all()
                or history.grad_norm_max.le(0).any()):
            raise ValueError(f"{run}: invalid training or selection history")
        np.testing.assert_array_equal(history.samples_drawn, history.step * config["batch_size"])
        if row.samples_drawn_total != row.steps_run * config["batch_size"] or (
            exposure.samples_drawn.sum() != row.samples_drawn_total
            or set(exposure.bearing_id) != set(meta["pilot"]["training"][row.treatment])
        ):
            raise ValueError(f"{run}: invalid training exposure")
        residuals = predictions.predicted_rul_minutes - predictions.rul_minutes
        by_bearing = predictions.assign(error=residuals).groupby("bearing_id")
        mae = by_bearing.error.agg(lambda error: np.abs(error).mean()).mean()
        rmse = by_bearing.error.agg(lambda error: np.sqrt(np.square(error).mean())).mean()
        np.testing.assert_allclose([row.validation_macro_mae_minutes, row.validation_macro_rmse_minutes], [mae, rmse])
        checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
        np.testing.assert_array_equal(checkpoint["feature_mean"], scaler.mean_)
        np.testing.assert_array_equal(checkpoint["feature_scale"], scaler.scale_)
        if checkpoint["target_scale_minutes"] != scale or checkpoint["best_step"] != row.best_step:
            raise ValueError(f"{run}: checkpoint scaler or selection differs")
        model = MODELS[row.model](
            input_size=len(checkpoint["feature_mean"]), hidden_size=config["hidden_size"],
            num_layers=config["num_layers"], output_activation=config["output_activation"],
        )
        model.load_state_dict(checkpoint["state_dict"])
        predicted, _, _ = validate(model, val.loader(scale, 128), scale, config)
        np.testing.assert_allclose(predicted, predictions.predicted_rul_minutes, rtol=1e-6, atol=1e-7)
        results.append({
            "candidate": row.candidate, "fold": row.fold, "treatment": row.treatment, "model": row.model,
            "seed": row.seed, "training_windows": len(train.inputs), "scoring_windows": len(predictions),
            "xjtu_samples_drawn": exposure.loc[exposure.bearing_id.str.startswith("XJTU-SY:"), "samples_drawn"].sum(),
            "pronostia_samples_drawn": exposure.loc[exposure.bearing_id.str.startswith("PRONOSTIA:"), "samples_drawn"].sum(),
            "checkpoint_max_abs_error_minutes": np.max(np.abs(predicted - predictions.predicted_rul_minutes)),
        })
    pd.DataFrame(results).to_csv(output / "VERIFIED_RUN_ARTIFACTS.csv", index=False)
    print(f"Verified prediction, training exposure and optimizer evidence for {len(results)} checkpoints.")


def plot_long_bearing(output, figures):
    diagnostics = output / "longest_bearing"
    trace = pd.read_csv(diagnostics / "PREDICTION_TRACE.csv")
    history = pd.read_csv(diagnostics / "TRAINING_HISTORY.csv")
    distributions = pd.read_csv(diagnostics / "RUL_DISTRIBUTIONS.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = {"lstm": "#225D89", "gru": "#A94829"}
    for model, records in trace.loc[trace.experiment.eq("C")].groupby("model"):
        ax = axes[0, 0]
        ax.plot(records.elapsed_seconds / 60, records.predicted_rul_minutes,
                color=colors[model], ls="--" if model == "lstm" else "-.", label=model.upper())
        curve = history.loc[history.experiment.eq("C") & history.model.eq(model)]
        axes[0, 1].plot(curve.epoch, curve.train_loss, c=colors[model], ls="-", label=f"{model.upper()} train")
        axes[0, 1].plot(curve.epoch, curve.val_loss, c=colors[model], ls="--", label=f"{model.upper()} validation")
        axes[1, 0].plot(curve.epoch, curve.grad_norm_mean, c=colors[model], label=model.upper())
    truth = trace.query("experiment == 'C' and model == 'lstm'")
    axes[0, 0].plot(truth.elapsed_seconds / 60, truth.rul_minutes, c="#252525", label="Actual")
    axes[0, 0].set(xlabel="Elapsed operating age (min)", ylabel="Remaining life (min)", title="Validation trajectory")
    axes[0, 1].set(xlabel="Epoch", ylabel="Smooth L1 (scaled target)", title="Loss")
    axes[1, 0].set(xlabel="Epoch", ylabel="Mean norm before clipping", title="Gradient norms")
    pop = distributions.query("experiment == 'C'").set_index("population")
    pops = [
        ("training_windows", "Training windows"), ("training_sampler_expectation", "Expected sampled training"),
        ("training_same_condition", "Same-condition training"), ("validation_windows", "Validation windows"),
    ]
    for y, (population, label) in enumerate(pops):
        record = pop.loc[population]
        axes[1, 1].plot([record.p05, record.p95], [y, y], c="#225D89")
        axes[1, 1].scatter(record.p50, y, c="#225D89", label="Median and 5th–95th percentiles" if y == 0 else None)
    axes[1, 1].set_yticks(range(len(pops)), [label for _, label in pops])
    axes[1, 1].invert_yaxis()
    axes[1, 1].set(xlabel="Remaining life (min)", title="Target median and 5th–95th percentiles")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        if ax is not axes[1, 1]:
            ax.legend(frameon=False)
    fig.suptitle("Phase 5 fold 14 · Integrated training on the longest validation history")
    save(fig, figures / "longest_bearing_diagnostics.png")


def plot_pairs(pairs, figures, filename, delta, title, xlabel):
    panels = list(pairs.groupby("model"))
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4), sharex=True, sharey=True, layout="constrained")
    for ax, (model, rows) in zip(np.atleast_1d(axes), panels):
        for marker, (seed, part) in zip(("o", "s", "^"), rows.groupby("seed")):
            ax.scatter(part[delta], part.fold.str[-2:], marker=marker, s=48, alpha=0.8, label=f"Seed {seed}")
        ax.axvline(0, color="#555555", ls=":", lw=1.2)
        ax.set(title=model.upper(), xlabel=xlabel)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("LOBO fold")
    axes[-1].legend(frameon=False)
    fig.suptitle(title)
    save(fig, figures / filename)


def plot_finalists(output, finalists, figures):
    long_fold = finalists.groupby("fold").validation_windows.max().idxmax()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True, layout="constrained")
    for row_index, (model, model_runs) in enumerate(finalists.groupby("model")):
        eligible = model_runs.loc[model_runs.fold.eq(long_fold)]
        for column, (seed, runs) in enumerate(eligible.groupby("seed")):
            ax = axes[row_index, column]
            for row in runs.itertuples():
                pred = pd.read_csv(locate(output, row) / "validation_predictions.csv")
                is_ref = row.candidate == "reference"
                ax.plot(pred.elapsed_seconds / 60, pred.predicted_rul_minutes,
                        ls="--" if is_ref else "-.", c="#225D89" if is_ref else "#A94829",
                        label="Reference" if is_ref else "Finalist")
            ax.plot(pred.elapsed_seconds / 60, pred.rul_minutes, c="#252525", lw=1.25, label="Actual")
            ax.set(title=f"{model.upper()} · Seed {seed}")
            ax.grid(alpha=0.2)
            if not column:
                ax.set_ylabel("Remaining life (min)")
            if row_index == 1:
                ax.set_xlabel("Elapsed operating age (min)")
    axes[0, -1].legend(handles=[
        Line2D([0], [0], color="#252525", label="Actual"),
        Line2D([0], [0], color="#225D89", linestyle="--", label="Reference"),
        Line2D([0], [0], color="#A94829", linestyle="-.", label="Finalist where distinct"),
    ], frameon=False)
    fig.suptitle(f"{long_fold} · Step-budget reference and screened finalists")
    save(fig, figures / "longest_bearing_finalists.png")


def summarize(output):
    match = pd.read_csv(output / "MATCHED_DATASET_RUNS.csv")
    search = pd.read_csv(output / "HYPERPARAMETER_SEARCH_RESULTS.csv")
    rows = pd.concat([match, search], ignore_index=True).drop_duplicates(
        ["candidate", "fold", "treatment", "model", "seed"], keep="first",
    )
    verify_artifacts(output, rows, Pilots())
    peers = pd.read_csv(output / "MATCHED_DATASET_COMPARISON.csv")
    finalists = pd.read_csv(output / "FINALIST_RESULTS.csv")
    finalist_pairs = pd.read_csv(output / "FINALIST_PAIRED_COMPARISON.csv")
    stability = finalists.groupby(["model", "candidate", "fold"], as_index=False).agg(
        seeds=("seed", "nunique"), mean_mae_minutes=(METRIC, "mean"), seed_sd_mae_minutes=(METRIC, "std"),
        mean_bias_minutes=("validation_bias_minutes", "mean"),
        mean_prediction_sd_minutes=("validation_prediction_sd_minutes", "mean"),
        mean_best_step=("best_step", "mean"), total_updates=("steps_run", "sum"),
        total_clipped_updates=("total_gradient_clip_steps", "sum"),
    )
    if not stability.seeds.eq(3).all():
        raise ValueError("Finalist stability requires all three seeds")
    stability.to_csv(output / "FINALIST_SEED_STABILITY.csv", index=False)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plot_long_bearing(output, figures)
    plot_pairs(peers, figures, "matched_dataset_mae.png", "C_minus_B_validation_macro_mae_minutes",
               "Matched validation comparison · Integrated treatment minus XJTU-SY only", "C − B MAE (min)")
    plot_pairs(finalist_pairs, figures, "finalist_mae.png", "delta_mae_minutes",
               "Screened preset minus step-budget reference", "Finalist − reference MAE (min)")
    plot_finalists(output, finalists, figures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    summarize(parser.parse_args().output)
