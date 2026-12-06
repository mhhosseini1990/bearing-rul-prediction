"""Verify Phase 5 validation artifacts and regenerate summary CSVs and figures."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.initial_training.run_training import EXPERIMENTS, KEY, MODELS, OUTPUT, load_json

TREATMENT_LABELS = {
    "A": "A · XJTU-SY, 32,768 samples",
    "B": "B · XJTU-SY, 2,560 samples",
    "C": "C · XJTU-SY + PRONOSTIA, 2,560 samples",
}


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tiny_figures(output, figures):
    tiny = pd.read_csv(output / "tiny/results.csv")
    if set(tiny.model) != set(MODELS) or not tiny.passed.all():
        raise ValueError("Both models must pass the tiny-overfit gate")
    tiny.to_csv(output / "TINY_OVERFIT_RESULTS.csv", index=False)
    history = pd.read_csv(output / "tiny/loss.csv")
    predictions = pd.read_csv(output / "tiny/predictions.csv")
    for row in tiny.itertuples():
        curve = history[history.model == row.model]
        predicted = predictions[predictions.model == row.model]
        np.testing.assert_array_equal(curve.optimizer_step, np.arange(row.steps + 1))
        if (not np.isfinite(curve.loss).all() or not np.isfinite(curve.grad_norm.iloc[1:]).all()
                or not curve.grad_norm.iloc[1:].gt(0).all() or len(predicted) != row.windows):
            raise ValueError(f"{row.model}: invalid tiny-overfit evidence")
        np.testing.assert_allclose(
            predicted.predicted_rul_scaled * row.target_scale_minutes, predicted.predicted_rul_minutes,
        )
        np.testing.assert_allclose([curve.loss.iloc[0], curve.loss.iloc[-1]],
                                   [row.initial_loss, row.final_loss])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    styles = {"lstm": ("#215B85", "-", "o"), "gru": ("#A94B26", "--", "^")}
    for model, (color, line, mark) in styles.items():
        curve = history[history.model == model]
        pred = predictions[predictions.model == model]
        axes[0].plot(curve.optimizer_step, curve.loss, color=color, linestyle=line, label=model.upper())
        axes[1].scatter(pred.rul_minutes, pred.predicted_rul_minutes, color=color, marker=mark,
                        s=28, alpha=0.8, label=model.upper())
    axes[0].set(xlabel="Optimizer step", ylabel="Smooth L1 (scaled RUL)", yscale="log", title="Training loss")
    limit = max(predictions.rul_minutes.max(), predictions.predicted_rul_minutes.max())
    axes[1].plot([0, limit], [0, limit], color="#5D6268", lw=1, linestyle=":", label="Perfect prediction")
    axes[1].set(xlabel="Actual RUL (min)", ylabel="Predicted RUL (min)", title="Final tiny-subset fit",
                xlim=(0, limit * 1.03), ylim=(0, limit * 1.03), aspect="equal")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Tiny overfit on the same 16 training windows")
    save(fig, figures / "tiny_overfit.png")


def verify_run(directory, settings, pilot):
    summary = load_json(directory / "summary.json")
    per_bearing = pd.read_csv(directory / "per_bearing.csv")
    prediction = pd.read_csv(directory / "predictions.csv")
    if (set(prediction.bearing_id) != set(pilot["validation"])
            or prediction.duplicated(KEY[:2]).any() or len(prediction) != summary["validation_windows"]):
        raise ValueError(f"Mismatched validation observations in {directory}")
    errors = prediction.assign(error=prediction.predicted_rul_minutes - prediction.rul_minutes)
    if not np.isfinite(errors.error).all():
        raise ValueError(f"Non-finite predictions in {directory}")
    for row in per_bearing.itertuples():
        residual = errors.loc[errors.bearing_id == row.bearing_id, "error"].to_numpy()
        if len(residual) != row.window_count:
            raise ValueError(f"Validation window count mismatch in {directory}")
        np.testing.assert_allclose(
            [np.abs(residual).mean(), np.sqrt((residual**2).mean()), residual.mean()],
            [row.mae_minutes, row.rmse_minutes, row.bias_minutes],
        )
    np.testing.assert_allclose(
        [per_bearing.mae_minutes.mean(), per_bearing.rmse_minutes.mean()],
        [summary["val_macro_mae_minutes"], summary["val_macro_rmse_minutes"]],
    )
    if summary["model"] == "lifetime_baseline":
        return summary, per_bearing, prediction, None
    curve = pd.read_csv(directory / "loss.csv")
    expected_steps = (summary["training_windows"] + settings["batch_size"] - 1) // settings["batch_size"]
    if (not np.isfinite(curve.select_dtypes(include="number").to_numpy()).all()
            or not curve.grad_norm_max.gt(0).all() or not curve.optimizer_steps.eq(expected_steps).all()
            or not settings["min_epochs"] <= len(curve) <= settings["max_epochs"]
            or len(curve) != summary["epochs_run"] or not (directory / "checkpoint.pt").is_file()
            or summary["best_epoch"] != int(curve.loc[curve.val_macro_mae_minutes.idxmin(), "epoch"])
            or summary["total_optimizer_steps"] != expected_steps * len(curve)):
        raise ValueError(f"Invalid optimization diagnostics or validation selection in {directory}")
    best = curve.loc[curve.epoch.eq(summary["best_epoch"])].iloc[0]
    np.testing.assert_allclose(summary["val_macro_mae_minutes"], best.val_macro_mae_minutes)
    summary.update(
        final_train_mae_minutes=curve.train_mae_minutes.iloc[-1],
        final_val_macro_mae_minutes=curve.val_macro_mae_minutes.iloc[-1],
        min_train_mae_minutes=curve.train_mae_minutes.min(),
        grad_norm_max_over_run=curve.grad_norm_max.max(),
        total_gradient_clip_steps=curve.gradient_clip_steps.sum(),
        val_prediction_sd_minutes=np.sqrt(per_bearing.prediction_variance_minutes2.mean()),
        val_target_sd_minutes=np.sqrt(per_bearing.target_variance_minutes2.mean()),
    )
    return summary, per_bearing, prediction, curve


def plot_fold(figures, fold, pilot, results):
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharey=True, layout="constrained")
    for row, name in enumerate(EXPERIMENTS):
        for col, model in enumerate(MODELS):
            summary, _, _, curve = results[name, model]
            ax = axes[row, col]
            ax.plot(curve.epoch, curve.train_loss, label="Training", color="#215B85")
            ax.plot(curve.epoch, curve.val_loss, label="Validation", color="#A94B26", linestyle="--")
            ax.axvline(summary["best_epoch"], color="#666666", lw=1, ls=":", label="Best validation MAE")
            ax.set(title=f"{TREATMENT_LABELS[name]} · {model.upper()}", ylim=(0, None))
            ax.grid(alpha=0.2)
            if not col:
                ax.set_ylabel("Smooth L1 (scaled RUL)")
            if row == 2:
                ax.set_xlabel("Epoch")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"{fold} · Training and validation loss")
    save(fig, figures / f"{fold}_loss.png")

    fig, axes = plt.subplots(
        len(pilot["validation"]), 3, squeeze=False, figsize=(13, 3.8 * len(pilot["validation"])),
        sharey="row", sharex="row", layout="constrained",
    )
    for row, bearing in enumerate(pilot["validation"]):
        for col, name in enumerate(EXPERIMENTS):
            ax = axes[row, col]
            for model, color, line, label in (
                ("lstm", "#215B85", "--", "LSTM"),
                ("gru", "#A94B26", "-.", "GRU"),
                ("lifetime_baseline", "#396B48", ":", "Lifetime baseline"),
            ):
                pred = results[name, model][2]
                pred = pred[pred.bearing_id == bearing]
                age = pred.elapsed_seconds / 60
                ax.plot(age, pred.predicted_rul_minutes, color=color, linestyle=line, label=label)
            ax.plot(age, pred.rul_minutes, color="#242424", linestyle="-", lw=1.5, label="Actual")
            ax.set(title=TREATMENT_LABELS[name], xlabel="Elapsed operating age (min)", ylim=(0, None))
            ax.grid(alpha=0.2)
        axes[row, 0].set_ylabel(f"{bearing}\nRemaining life (min)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"{fold} · Matched XJTU-SY validation trajectories")
    save(fig, figures / f"{fold}_validation_rul.png")


def summarize(output, first_only):
    config = load_json(output / "RUN_CONFIG.json")
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    tiny_figures(output, figures)
    summaries, bearings, predictions = [], [], []
    pilots = config["pilot_folds"]
    if first_only:
        pilots = {config["first_pilot"]: pilots[config["first_pilot"]]}
    for fold, pilot in pilots.items():
        results = {
            (name, model): verify_run(output / "runs" / fold / name / model, config["settings"], pilot)
            for name in EXPERIMENTS for model in (*MODELS, "lifetime_baseline")
        }
        anchor = results["A", "lstm"][2][KEY]
        for summary, per_bearing, prediction, _ in results.values():
            pd.testing.assert_frame_equal(anchor, prediction[KEY])
            summaries.append(summary)
            bearings.append(per_bearing)
            predictions.append(prediction)
        np.testing.assert_array_equal(
            results["A", "lifetime_baseline"][2].predicted_rul_minutes,
            results["B", "lifetime_baseline"][2].predicted_rul_minutes,
        )
        plot_fold(figures, fold, pilot, results)
    summary = pd.DataFrame(summaries)
    order = ["fold", "experiment", "model", "val_macro_mae_minutes", "val_macro_rmse_minutes"]
    summary[[*order, *summary.columns.drop(order)]].to_csv(output / "INITIAL_TRAINING_RESULTS.csv", index=False)
    pd.concat(bearings, ignore_index=True).to_csv(output / "PER_BEARING_VALIDATION_RESULTS.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "VALIDATION_PREDICTIONS.csv", index=False)
    print(f"Verified and summarized {len(summary)} runs across {len(pilots)} matched folds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--first-only", action="store_true", help="Verify and summarize the first pilot")
    args = parser.parse_args()
    summarize(args.output, args.first_only)
