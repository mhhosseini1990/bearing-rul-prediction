"""Equal-bearing and secondary window-weighted metrics for saved Phase 9 predictions."""

import numpy as np
import pandas as pd

from bearing_rul.evaluation.bearing_metrics import evaluate_per_bearing_minutes

SEED_KEYS = ["seed", "bearing_id"]
PRIMARY = ("macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes")
SECONDARY = ("pooled_mae_minutes", "pooled_rmse_minutes", "pooled_bias_minutes")


def bearing_scores(frame):
    """Reduce each bearing and seed to one score while retaining source and condition."""
    data = frame.assign(error=frame.predicted_rul_minutes - frame.rul_minutes)
    rows = []
    for seed, scoped in data.groupby("seed", dropna=False, sort=False):
        primary = evaluate_per_bearing_minutes(
            scoped, actual_col="rul_minutes", pred_col="predicted_rul_minutes",
        )
        groups = scoped.groupby("bearing_id")
        diagnostic = pd.DataFrame({
            "mean_signed_error_minutes": groups.error.mean(),
            "underprediction_fraction": groups.error.agg(lambda error: error.lt(0).mean()),
            "overprediction_fraction": groups.error.agg(lambda error: error.gt(0).mean()),
            "mean_actual_rul_minutes": groups.rul_minutes.mean(),
            "mean_predicted_rul_minutes": groups.predicted_rul_minutes.mean(),
        })
        merged = primary.merge(diagnostic, left_on="bearing_id", right_index=True, validate="one_to_one")
        rows.append(merged.assign(seed=seed))
    result = pd.concat(rows, ignore_index=True)
    details = frame[["bearing_id", "fold", "dataset_source", "condition"]].drop_duplicates()
    life = (frame.elapsed_seconds / 60 + frame.rul_minutes).groupby(frame.bearing_id).first()
    return result.assign(prediction_bias_minutes=result.mean_signed_error_minutes).merge(
        details.assign(recorded_lifetime_minutes=details.bearing_id.map(life)),
        on="bearing_id", validate="many_to_one",
    )


def aggregate(frame):
    """Summarize repeated seeds without replacing per-bearing RMSE by pooled RMSE."""
    counts = {
        "eligible_bearings": frame.bearing_id.nunique(),
        "unique_observations": len(frame[["bearing_id", "elapsed_seconds"]].drop_duplicates()),
        "evaluated_predictions": len(frame),
    }
    if frame.empty:
        return {**counts, **{key: np.nan for key in (*PRIMARY, *SECONDARY,
                                                      "macro_underprediction_fraction", "macro_overprediction_fraction")}}
    by_bearing = bearing_scores(frame)
    residuals = frame.predicted_rul_minutes - frame.rul_minutes
    return {
        **counts,
        "macro_mae_minutes": by_bearing.mae_minutes.mean(),
        "macro_rmse_minutes": by_bearing.rmse_minutes.mean(),
        "macro_bias_minutes": by_bearing.mean_signed_error_minutes.mean(),
        "pooled_mae_minutes": residuals.abs().mean(),
        "pooled_rmse_minutes": np.sqrt(residuals.pow(2).mean()),
        "pooled_bias_minutes": residuals.mean(),
        "macro_underprediction_fraction": by_bearing.underprediction_fraction.mean(),
        "macro_overprediction_fraction": by_bearing.overprediction_fraction.mean(),
    }


def model_aggregates(frame, dimensions=()):
    """Emit per-seed and all-seed summaries, with a single unseeded benchmark row."""
    result = []
    group_by = ["model", *dimensions]
    for keys, values in frame.groupby(group_by, sort=True, observed=True):
        label = dict(zip(group_by, keys))
        seeds = values.seed.dropna().unique()
        if len(seeds):
            for seed in sorted(seeds):
                result.append({**label, "seed": int(seed), "seed_scope": "single_seed",
                               **aggregate(values.loc[values.seed.eq(seed)])})
        result.append({**label, "seed": None, "seed_scope": "three_seed_mean" if len(seeds) else "unseeded",
                       **aggregate(values)})
    return pd.DataFrame(result)
