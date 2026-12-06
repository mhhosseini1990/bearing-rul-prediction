"""Validation-only recurrent training for the matched Phase 5 pilots."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from bearing_rul.data.lobo_preprocessing import Windows, inverse_target
from bearing_rul.evaluation.bearing_metrics import evaluate_per_bearing_minutes
from bearing_rul.features.fixed_features import FEATURE_NAMES
from bearing_rul.models.gru import GRURegressor
from bearing_rul.models.lstm import LSTMRegressor

MODELS = {"lstm": LSTMRegressor, "gru": GRURegressor}


def build_training(model_name, config):
    torch.manual_seed(config["seed"])
    model = MODELS[model_name](
        input_size=len(FEATURE_NAMES), hidden_size=config["hidden_size"],
        num_layers=config["num_layers"], output_activation=config["output_activation"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    return model, optimizer


def train_step(model, optimizer, x, y, clip):
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.smooth_l1_loss(model(x), y)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    if any(parameter.grad is None for parameter in model.parameters()):
        raise RuntimeError("Missing gradient for a model parameter")
    norm = nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), norm.item()


@torch.inference_mode()
def evaluate(model, loader, scale):
    model.eval()
    loss = 0.0
    predictions = []
    for x, y in loader:
        prediction = model(x)
        if not torch.isfinite(prediction).all():
            raise ValueError("Non-finite model prediction")
        loss += nn.functional.smooth_l1_loss(prediction, y, reduction="sum").item()
        predictions.append(prediction.flatten().numpy().astype(np.float64))
    scaled = np.concatenate(predictions)
    return loss / len(scaled), inverse_target(scaled, scale), scaled


def prediction_frame(windows, prediction):
    return windows.trace[["bearing_id", "observation_index", "elapsed_seconds", "rul_minutes"]].assign(
        predicted_rul_minutes=prediction,
    )


def score(predictions):
    metrics = evaluate_per_bearing_minutes(
        predictions, actual_col="rul_minutes", pred_col="predicted_rul_minutes",
    )
    errors = predictions.assign(
        bias_minutes=predictions.predicted_rul_minutes - predictions.rul_minutes,
    )
    groups = errors.groupby("bearing_id")
    stats = pd.DataFrame({
        "bias_minutes": groups.bias_minutes.mean(),
        "prediction_variance_minutes2": groups.predicted_rul_minutes.var(ddof=0),
        "target_variance_minutes2": groups.rul_minutes.var(ddof=0),
    })
    return metrics.merge(stats, left_on="bearing_id", right_index=True, validate="one_to_one")


def fit_pilot(train, val, scale, model_name, config):
    model, optimizer = build_training(model_name, config)
    batch_size = config["batch_size"]
    batches = train.loader(scale, batch_size, sampling_seed=config["seed"])
    train_eval = train.loader(scale, batch_size)
    val_eval = val.loader(scale, batch_size)
    best_mae, best_epoch, stale = np.inf, 0, 0
    history, bearing_history = [], []
    reason = "max_epochs"
    started = perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        norms = []
        sampled_loss = 0.0
        for x, y in batches:
            loss, norm = train_step(model, optimizer, x, y, config["gradient_clip"])
            sampled_loss += loss * len(x)
            norms.append(norm)
        if not any(norms):
            raise RuntimeError(f"Zero gradient throughout epoch {epoch} for {model_name}")
        train_loss, train_pred, _ = evaluate(model, train_eval, scale)
        val_loss, val_pred, _ = evaluate(model, val_eval, scale)
        predictions = prediction_frame(val, val_pred)
        per_bearing = score(predictions).assign(epoch=epoch)
        bearing_history.append(per_bearing)
        val_mae = per_bearing.mae_minutes.mean()
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "sampled_train_loss": sampled_loss / len(train.inputs),
            "train_mae_minutes": np.abs(train_pred - train.rul_minutes).mean(),
            "val_mae_minutes": np.abs(val_pred - val.rul_minutes).mean(),
            "val_macro_mae_minutes": val_mae, "val_macro_rmse_minutes": per_bearing.rmse_minutes.mean(),
            "train_bias_minutes": (train_pred - train.rul_minutes).mean(),
            "val_bias_minutes": (val_pred - val.rul_minutes).mean(),
            "train_prediction_variance_minutes2": train_pred.var(),
            "val_prediction_variance_minutes2": val_pred.var(),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "grad_norm_min": min(norms), "grad_norm_mean": np.mean(norms),
            "grad_norm_max": max(norms), "gradient_clip_steps": sum(
                norm > config["gradient_clip"] for norm in norms
            ),
            "training_windows": len(train.inputs), "optimizer_steps": len(norms),
            "cumulative_optimizer_steps": epoch * len(batches),
            "elapsed_seconds": perf_counter() - started,
        })
        if val_mae < best_mae:
            best_mae, best_epoch, stale = val_mae, epoch, 0
            best_state = deepcopy(model.state_dict())
            best_predictions = predictions
        else:
            stale += 1
        if epoch >= config["min_epochs"] and stale >= config["patience"]:
            reason = "validation_patience"
            break
    summary = {
        **history[best_epoch - 1], "best_epoch": best_epoch, "epochs_run": epoch,
        "stop_reason": reason, "optimizer_steps_per_epoch": len(batches),
        "total_optimizer_steps": epoch * len(batches), "runtime_seconds": perf_counter() - started,
        "target_scale_minutes": scale, "validation_windows": len(val.inputs),
    }
    return best_state, best_predictions, pd.DataFrame(history), pd.concat(bearing_history), summary


def tiny_overfit(train, scale, model_name, config):
    # Quantile-spaced windows over the realized training RUL range, with stable tie order.
    ordered = np.argsort(train.rul_minutes, kind="stable")
    indices = ordered[np.linspace(0, len(ordered) - 1, num=config["tiny_windows"], dtype=int)]
    subset = Windows(train.inputs[indices], train.rul_minutes[indices], train.trace.iloc[indices], ())
    loader = subset.loader(scale, len(indices))
    x, y = next(iter(loader))
    roundtrip_error = np.max(np.abs(inverse_target(y.numpy().ravel().astype(float), scale) - subset.rul_minutes))
    np.testing.assert_allclose(
        inverse_target(y.numpy().ravel().astype(float), scale), subset.rul_minutes, rtol=1e-7, atol=1e-6,
    )
    model, optimizer = build_training(model_name, config)
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    initial_loss, initial_pred, _ = evaluate(model, loader, scale)
    model.train()
    history = [(0, initial_loss, np.nan)]
    for step in range(1, config["tiny_steps"] + 1):
        _, norm = train_step(model, optimizer, x, y, config["gradient_clip"])
        if not norm:
            raise RuntimeError(f"{model_name}: zero tiny-overfit gradient at step {step}")
        updated_loss, _, _ = evaluate(model, loader, scale)
        history.append((step, updated_loss, norm))
        model.train()
    final_loss, prediction, scaled = evaluate(model, loader, scale)
    np.testing.assert_allclose(prediction, scaled * scale, rtol=0, atol=0)
    reduction = 1 - final_loss / initial_loss
    pred_std = prediction.std()
    target_std = subset.rul_minutes.std()
    parameter_delta = max(
        (before - after.detach()).abs().max().item() for before, after in zip(initial, model.parameters())
    )
    mae = np.abs(prediction - subset.rul_minutes).mean()
    if (reduction < config["tiny_min_loss_reduction"] or target_std <= 0
            or pred_std < 0.5 * target_std or parameter_delta <= 0 or mae > 0.1 * target_std):
        raise RuntimeError(
            f"{model_name}: tiny overfit failed (reduction={reduction:.3f}, MAE={mae:.3f}, "
            f"prediction SD={pred_std:.3f}, target SD={target_std:.3f}, parameter delta={parameter_delta:.3g})"
        )
    summary = {
        "model": model_name, "passed": True, "windows": len(indices), "steps": config["tiny_steps"],
        "initial_loss": initial_loss, "final_loss": final_loss, "loss_reduction_fraction": reduction,
        "final_mae_minutes": mae, "target_std_minutes": target_std, "prediction_std_minutes": pred_std,
        "max_parameter_change": parameter_delta, "min_grad_norm": min(row[2] for row in history[1:]),
        "max_grad_norm": max(row[2] for row in history[1:]), "target_scale_minutes": scale,
        "max_target_roundtrip_error_minutes": roundtrip_error,
    }
    predictions = prediction_frame(subset, prediction).assign(
        initial_predicted_rul_minutes=initial_pred, predicted_rul_scaled=scaled, model=model_name,
    )
    curve = pd.DataFrame(history, columns=["optimizer_step", "loss", "grad_norm"]).assign(model=model_name)
    return summary, curve, predictions


def lifetime_baseline(train_rows, val):
    """Estimate mean residual life from equally weighted surviving training bearings."""
    lifetimes = train_rows.groupby("bearing_id").failure_elapsed_seconds.first().to_numpy() / 60
    ages = val.trace.elapsed_seconds.to_numpy() / 60
    remaining = lifetimes[None, :] - ages[:, None]
    survivors = (remaining >= 0).sum(axis=1)
    prediction = np.maximum(remaining, 0).sum(axis=1) / np.maximum(survivors, 1)
    return prediction_frame(val, prediction).assign(training_bearings_at_risk=survivors)
