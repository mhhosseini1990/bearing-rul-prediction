"""Step-budgeted, validation-only recurrent training for Phase 6."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from bearing_rul.data.lobo_preprocessing import inverse_target
from bearing_rul.data.window_sampling import bearing_sampler
from bearing_rul.training.pilot_training import build_training, prediction_frame, score


@torch.inference_mode()
def validate(model, loader, scale, config):
    model.eval()
    device = next(model.parameters()).device
    predictions, n_negative, loss = [], 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        raw = model(x)
        if not torch.isfinite(raw).all():
            raise RuntimeError("Non-finite validation prediction")
        n_negative += int((raw < 0).sum())
        loss += nn.functional.smooth_l1_loss(raw, y, reduction="sum", beta=config["beta"]).item()
        predictions.append(raw.flatten().clamp_min(0).cpu().numpy().astype(float))
    scaled = np.concatenate(predictions)
    return inverse_target(scaled, scale), loss / len(scaled), n_negative / len(scaled)


def fit_steps(train, val, scale, name, config, budget, *, weights=None, window_draws=None, device="cpu"):
    model, optimizer = build_training(name, config)
    model.to(device)
    if torch.device(device).type != "cpu":
        # Build after moving parameters so the optimizer always holds the live tensors.
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
    schedule = config["scheduler"]
    scheduler = None if schedule is None else torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", threshold=0, **schedule,
    )
    interval = budget["evaluation_steps"]
    batch_size = config["batch_size"]
    val_loader = val.loader(scale, 128)
    inputs = torch.from_numpy(train.inputs).to(device)
    targets = torch.tensor(train.rul_minutes / scale, dtype=torch.float32, device=device).reshape(-1, 1)
    sampler = bearing_sampler(train.trace.bearing_id, config["seed"])
    draw_weights = sampler.weights if weights is None else torch.as_tensor(weights, dtype=torch.double)
    if window_draws is not None:
        final_draws, best_draws = window_draws
        if final_draws.shape != (len(inputs),) or best_draws.shape != (len(inputs),):
            raise ValueError("Window draw buffers must cover the training windows")
        final_draws.fill(0)
        best_draws.fill(0)
    owner_codes, owners = pd.factorize(train.trace.bearing_id, sort=True)
    exposures = np.zeros(len(owners), dtype=np.int64)
    best_mae, best_step, stale = np.inf, 0, 0
    records, per_bearing_history = [], []
    reason = "maximum_steps"
    started = perf_counter()
    for step in range(interval, budget["maximum_steps"] + 1, interval):
        used_lr = optimizer.param_groups[0]["lr"]
        model.train()
        draw = torch.multinomial(draw_weights, interval * batch_size, True, generator=sampler.generator)
        exposures += np.bincount(owner_codes[draw.numpy()], minlength=len(owners))
        if window_draws is not None:
            final_draws += np.bincount(draw.numpy(), minlength=len(inputs))
        norms, losses, scaled_errors = [], [], []
        for indices in draw.to(device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            scaled_y = targets[indices]
            raw = model(inputs[indices])
            loss = nn.functional.smooth_l1_loss(raw, scaled_y, beta=config["beta"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"{name}: non-finite loss within validation interval ending at {step}")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            norms.append(norm.item())
            losses.append(loss.item())
            scaled_errors.append((raw.detach().clamp_min(0) - scaled_y).abs().mean().item())
        if not any(norms):
            raise RuntimeError(f"{name}: all gradients are zero for the interval ending at {step}")
        val_pred, val_loss, negatives = validate(model, val_loader, scale, config)
        predictions = prediction_frame(val, val_pred)
        per_bearing = score(predictions).assign(step=step)
        per_bearing_history.append(per_bearing)
        mae = float(per_bearing.mae_minutes.mean())
        if scheduler is not None:
            scheduler.step(mae)
        records.append({
            "step": step, "samples_drawn": step * batch_size,
            "effective_epochs": step * batch_size / len(inputs),
            "training_sampled_loss": float(np.mean(losses)),
            "training_sampled_mae_minutes": float(np.mean(scaled_errors) * scale),
            "validation_loss": val_loss, "validation_macro_mae_minutes": mae,
            "validation_macro_rmse_minutes": float(per_bearing.rmse_minutes.mean()),
            "validation_bias_minutes": float(per_bearing.bias_minutes.mean()),
            "validation_prediction_sd_minutes": float(np.sqrt(per_bearing.prediction_variance_minutes2.mean())),
            "validation_target_sd_minutes": float(np.sqrt(per_bearing.target_variance_minutes2.mean())),
            "negative_raw_validation_fraction": negatives,
            "grad_norm_min": min(norms), "grad_norm_mean": float(np.mean(norms)), "grad_norm_max": max(norms),
            "gradient_clip_steps": sum(norm > config["gradient_clip"] for norm in norms),
            "learning_rate": used_lr, "next_learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": perf_counter() - started,
        })
        if mae < best_mae:
            best_mae, best_step, stale = mae, step, 0
            best_state = deepcopy(model.state_dict())
            best_predictions = predictions
            if window_draws is not None:
                np.copyto(best_draws, final_draws)
        else:
            stale += 1
        if step >= budget["minimum_steps"] and stale >= budget["patience_intervals"]:
            reason = "validation_patience" if step < budget["maximum_steps"] else reason
            break
    best = records[best_step // interval - 1]
    summary = {
        **best, "best_step": best_step, "steps_run": step, "stop_reason": reason,
        "max_steps": budget["maximum_steps"],
        "samples_drawn_total": int(exposures.sum()), "effective_epochs_total": step * batch_size / len(inputs),
        "training_windows": len(inputs), "validation_windows": len(val.inputs),
        "training_bearings": len(owners), "target_scale_minutes": scale,
        "last_validation_mae_minutes": records[-1]["validation_macro_mae_minutes"],
        "last_validation_bias_minutes": records[-1]["validation_bias_minutes"],
        "maximum_preclip_gradient_norm": max(record["grad_norm_max"] for record in records),
        "total_gradient_clip_steps": sum(record["gradient_clip_steps"] for record in records),
        "runtime_seconds": perf_counter() - started,
    }
    exposure = pd.DataFrame({
        "bearing_id": owners, "eligible_training_windows": np.bincount(owner_codes),
        "samples_drawn": exposures,
    })
    return best_state, best_predictions, pd.DataFrame(records), pd.concat(per_bearing_history), exposure, summary
