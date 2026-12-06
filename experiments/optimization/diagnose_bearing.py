"""Reproduce the Phase 5 longest-bearing predictions and inspect training support."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.initial_training.run_training import (
    BASELINE, INTEGRATED, OUTPUT as PHASE5, MODELS, load_json, load_pilots, prepare_treatment,
)

OUTPUT = PHASE5.parent / "phase_6"
QUANTILES = (("p05", .05), ("p50", .50), ("p90", .90), ("p95", .95), ("p99", .99))


def describe(values, weights=None):
    values = np.asarray(values)
    if weights is None:
        quantiles = np.quantile(values, [q for _, q in QUANTILES])
    else:
        order = np.argsort(values, kind="stable")
        cdf = np.cumsum(np.asarray(weights)[order])
        quantiles = values[order][np.searchsorted(cdf, cdf[-1] * np.array([q for _, q in QUANTILES]))]
    return {"minimum": float(values.min()), "maximum": float(values.max()),
            **{name: float(value) for (name, _), value in zip(QUANTILES, quantiles)}}


def inspect_checkpoint(directory, train, val, scaler, scale, model_name):
    summary = load_json(directory / "summary.json")
    history = pd.read_csv(directory / "loss.csv")
    checkpoint = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    settings = checkpoint["config"]
    assert checkpoint["target_scale_minutes"] == scale
    np.testing.assert_array_equal(checkpoint["feature_mean"], scaler.mean_)
    np.testing.assert_array_equal(checkpoint["feature_scale"], scaler.scale_)
    model = MODELS[model_name](len(checkpoint["feature_names"]), settings["hidden_size"],
                              settings["num_layers"], settings["output_activation"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logits, predictions = [], []
    with model.output_layer.register_forward_hook(lambda _layer, _input, out: logits.append(out.flatten())), (
        torch.inference_mode()
    ):
        for x, _ in val.loader(scale, settings["batch_size"]):
            predictions.append(model(x).flatten())
    logits = torch.cat(logits)
    scaled = torch.cat(predictions)
    np.testing.assert_allclose(scaled.numpy(), F.softplus(logits).numpy(), rtol=1e-6)
    minutes = scaled.numpy().astype(float) * scale
    saved = pd.read_csv(directory / "predictions.csv")
    np.testing.assert_array_equal(saved.elapsed_seconds, val.trace.elapsed_seconds)
    np.testing.assert_allclose(saved.predicted_rul_minutes, minutes, rtol=1e-6)
    true = val.rul_minutes
    errors = minutes - true
    np.testing.assert_allclose(np.abs(errors).mean(), summary["val_macro_mae_minutes"], rtol=1e-6)
    beta = 1.0
    scaled_errors = errors / scale
    scaled_torch_target = torch.as_tensor(true / scale, dtype=scaled.dtype)
    val_loss = F.smooth_l1_loss(scaled, scaled_torch_target, beta=beta).item()
    np.testing.assert_allclose(val_loss, history.loc[history.epoch == summary["best_epoch"], "val_loss"],
                               rtol=1e-6)
    derivative = logits.sigmoid().numpy()
    traces = saved.assign(
        output_logit=logits.numpy(), prediction_scaled=scaled.numpy(),
        target_scaled=true / scale, residual_scaled=scaled_errors, residual_minutes=errors,
        softplus_derivative=derivative, smooth_l1_linear_region=np.abs(scaled_errors) >= beta,
    )
    metrics = {
        "best_epoch": summary["best_epoch"], "target_scale_minutes": scale,
        "scaled_prediction_min": float(scaled.min()), "scaled_prediction_max": float(scaled.max()),
        "scaled_target_max": true.max() / scale,
        "prediction_min_minutes": minutes.min(), "prediction_max_minutes": minutes.max(),
        "bias_minutes": errors.mean(), "fraction_underpredicted": (errors < 0).mean(),
        "prediction_sd_minutes": minutes.std(), "target_sd_minutes": true.std(),
        "softplus_derivative_min": derivative.min(), "softplus_derivative_max": derivative.max(),
        "smooth_l1_beta": beta, "val_fraction_in_linear_region": (np.abs(scaled_errors) >= beta).mean(),
        "train_loss_first": history.train_loss.iloc[0], "train_loss_last": history.train_loss.iloc[-1],
        "val_loss_first": history.val_loss.iloc[0], "val_loss_last": history.val_loss.iloc[-1],
        "min_preclip_grad_norm": history.grad_norm_min.min(),
        "max_preclip_grad_norm": history.grad_norm_max.max(),
        "clipped_steps": int(history.gradient_clip_steps.sum()),
    }
    return metrics, traces, history


def diagnose(output):
    settings = load_json(PHASE5 / "RUN_CONFIG.json")
    torch.set_num_threads(settings["settings"]["cpu_threads"])
    pilots, frames, provenance = load_pilots(BASELINE, INTEGRATED, settings["settings"])
    if pilots != settings["pilot_folds"] or provenance != settings["provenance"]:
        raise ValueError("Phase 5 fold or source provenance differs")
    phase5_scores = pd.read_csv(PHASE5 / "PER_BEARING_VALIDATION_RESULTS.csv")
    fold = phase5_scores.loc[phase5_scores.window_count.idxmax(), "fold"]
    pilot = pilots[fold]
    output.mkdir(parents=True, exist_ok=True)
    runs, predictions, histories, distributions, bearings, age_bands = [], [], [], [], [], []
    for experiment, frame in frames.items():
        rows, train, val, scaler, scale = prepare_treatment(frame, pilot, experiment, settings["settings"])
        val_rows = frame[frame.bearing_id.isin(pilot["validation"])]
        counts = train.trace.bearing_id.value_counts()
        weights = 1 / train.trace.bearing_id.map(counts).to_numpy()
        eligible = train.trace.merge(rows[["bearing_id", "condition"]].drop_duplicates(),
                                     on="bearing_id", validate="many_to_one")
        val_conditions = set(val_rows.condition)
        same_condition = eligible[eligible.condition.isin(val_conditions)]
        matched_max = same_condition.rul_minutes.max()
        for population, values, probability in (
            ("training_windows", train.rul_minutes, None),
            ("training_sampler_expectation", train.rul_minutes, weights),
            ("training_same_condition", same_condition.rul_minutes, None),
            ("validation_windows", val.rul_minutes, None),
        ):
            distributions.append({
                "experiment": experiment, "population": population, "n_windows": len(values),
                "target_scale_minutes": scale, **describe(values, probability),
                "fraction_rul_above_training_scale": np.average(values > scale, weights=probability),
            })
        for partition, part in (("train", rows), ("validation", val_rows)):
            for bearing, group in part.groupby("bearing_id"):
                end = group.iloc[settings["settings"]["sequence_length"] - 1:].rul_minutes
                bearings.append({
                    "experiment": experiment, "partition": partition, "bearing_id": bearing,
                    "dataset_source": group.dataset_source.iloc[0], "condition": group.condition.iloc[0],
                    "lifetime_minutes": group.failure_elapsed_seconds.iloc[0] / 60,
                    "eligible_windows": len(end), "max_scored_rul_minutes": end.max(),
                    "mean_rul_minutes": end.mean(), "sampler_probability": (
                        1 / len(counts) if partition == "train" else np.nan
                    ),
                })
        for model in MODELS:
            directory = PHASE5 / "runs" / fold / experiment / model
            metrics, trace, history = inspect_checkpoint(directory, train, val, scaler, scale, model)
            identity = {"experiment": experiment, "model": model}
            runs.append({**identity, **metrics,
                         "val_fraction_above_same_condition_training_max": (val.rul_minutes > matched_max).mean(),
                         "val_fraction_above_all_training_max": (val.rul_minutes > train.rul_minutes.max()).mean()})
            predictions.append(trace.assign(**identity))
            histories.append(history.assign(**identity))
            for quartile, chunk in enumerate(np.array_split(np.arange(len(trace)), 4), start=1):
                group = trace.iloc[chunk]
                age_bands.append({
                    **identity, "chronological_quartile": quartile, "windows": len(group),
                    "age_start_minutes": group.elapsed_seconds.min() / 60,
                    "age_end_minutes": group.elapsed_seconds.max() / 60,
                    "actual_mean_minutes": group.rul_minutes.mean(),
                    "prediction_mean_minutes": group.predicted_rul_minutes.mean(),
                    "bias_minutes": group.residual_minutes.mean(),
                    "mae_minutes": group.residual_minutes.abs().mean(),
                })
    for name, result in {
        "CHECKPOINT_DIAGNOSTICS": pd.DataFrame(runs), "RUL_DISTRIBUTIONS": pd.DataFrame(distributions),
        "BEARING_LIFETIMES": pd.DataFrame(bearings), "PREDICTION_TRACE": pd.concat(predictions),
        "TRAINING_HISTORY": pd.concat(histories), "AGE_QUARTILE_ERRORS": pd.DataFrame(age_bands),
    }.items():
        result.to_csv(output / f"{name}.csv", index=False)
    print(f"Verified six Phase 5 checkpoints for {fold}, {', '.join(pilot['validation'])}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "longest_bearing")
    diagnose(parser.parse_args().output)
