"""Independently recompute published Phase 9 metrics from persisted prediction tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.final_evaluation.evaluate_models import OUTPUT, PHASE8, ROOT, atomic_json, load_json, sha256_file
from experiments.final_evaluation.summarize_results import RANGES


def read(output, name):
    return pd.read_csv(output / name, float_precision="round_trip")


def restrict(predictions, row):
    values = predictions.loc[predictions.model.eq(row.model)]
    if "seed" in row._fields and pd.notna(row.seed):
        values = values.loc[values.seed.eq(row.seed)]
    if "bearing_id" in row._fields and pd.notna(row.bearing_id):
        values = values.loc[values.bearing_id.eq(row.bearing_id)]
    for column in ("dataset_source", "condition"):
        if column in row._fields:
            expected = getattr(row, column)
            if pd.notna(expected) and expected != "all":
                values = values.loc[values[column].eq(expected)]
    if getattr(row, "scope", "") == "long_lived":
        values = values.loc[(values.elapsed_seconds / 60 + values.rul_minutes) > 500]
    return values


def independent(values, pred_col="predicted_rul_minutes"):
    """Reduce NumPy residual arrays without the project's production metric functions."""
    residual = values[pred_col].to_numpy(dtype=float) - values.rul_minutes.to_numpy(dtype=float)
    if not len(residual):
        return {key: np.nan for key in (
            "macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes", "pooled_mae_minutes",
            "pooled_rmse_minutes", "pooled_bias_minutes", "macro_underprediction_fraction", "macro_overprediction_fraction",
        )}
    bearing = []
    for positions in values.groupby(["bearing_id", "seed"], dropna=False).indices.values():
        error = residual[positions]
        bearing.append([np.mean(np.abs(error)), np.sqrt(np.mean(error**2)), np.mean(error),
                        np.mean(error < 0), np.mean(error > 0)])
    macro = np.mean(bearing, axis=0)
    return {
        "macro_mae_minutes": macro[0], "macro_rmse_minutes": macro[1], "macro_bias_minutes": macro[2],
        "macro_underprediction_fraction": macro[3], "macro_overprediction_fraction": macro[4],
        "pooled_mae_minutes": np.mean(np.abs(residual)), "pooled_rmse_minutes": np.sqrt(np.mean(residual**2)),
        "pooled_bias_minutes": np.mean(residual),
    }


def count_checks(row, values):
    for name, count in (
        ("eligible_bearings", values.bearing_id.nunique()),
        ("unique_observations", len(values[["bearing_id", "elapsed_seconds"]].drop_duplicates())),
        ("evaluated_predictions", len(values)), ("window_count", len(values)),
    ):
        if name in row._fields and pd.notna(getattr(row, name)) and getattr(row, name) != count:
            raise AssertionError(f"{name} disagrees with saved predictions for {row}")


def assert_values(row, metrics):
    keys = [key for key in metrics if key in row._fields]
    np.testing.assert_allclose(
        [getattr(row, key) for key in keys], [metrics[key] for key in keys], rtol=1e-10, atol=1e-9,
        equal_nan=True,
    )


def check_aggregate(output, name, predictions):
    table = read(output, name)
    for row in table.itertuples(index=False):
        values = restrict(predictions, row)
        if "rul_range" in row._fields:
            values = values.loc[RANGES[row.rul_range][1](values.rul_minutes)]
        results = independent(values)
        results["mean_signed_error_minutes"] = results["macro_bias_minutes"]
        if name == "PREDICTION_BIAS_ANALYSIS.csv" and row.scope == "bearing":
            # This slice publishes per-bearing seed means only.
            results = {key: value for key, value in results.items() if not key.startswith("pooled_")}
        count_checks(row, values)
        assert_values(row, results)
    return len(table)


def check_per_bearing(table, predictions):
    result = []
    for row in table.itertuples(index=False):
        values = restrict(predictions, row)
        error = values.predicted_rul_minutes.to_numpy() - values.rul_minutes.to_numpy()
        metrics = {
            "mae_minutes": np.abs(error).mean(), "rmse_minutes": np.sqrt(np.mean(error**2)),
            "mean_signed_error_minutes": error.mean(), "prediction_bias_minutes": error.mean(),
            "underprediction_fraction": np.mean(error < 0), "overprediction_fraction": np.mean(error > 0),
            "mean_actual_rul_minutes": values.rul_minutes.mean(),
            "mean_predicted_rul_minutes": values.predicted_rul_minutes.mean(),
        }
        count_checks(row, values)
        assert_values(row, metrics)
        result.append({"model": row.model, "seed": row.seed, "bearing_id": row.bearing_id,
                       "dataset_source": row.dataset_source, **metrics})
    return pd.DataFrame(result)


def check_seed_table(table, scores):
    for row in table.itertuples(index=False):
        values = restrict(scores, row).groupby("seed")[["mae_minutes", "rmse_minutes", "prediction_bias_minutes"]].mean()
        expected = {"seed_count": len(values)}
        for field in values:
            samples = values[field].to_numpy()
            expected.update({f"mean_{field}": samples.mean(), f"sd_{field}": samples.std(ddof=1),
                             f"min_{field}": samples.min(), f"max_{field}": samples.max()})
            expected.update({f"seed_{int(seed)}_{field}": val for seed, val in values[field].items()})
        assert_values(row, expected)


def check_benchmark_predictions(benchmark):
    for fold, data in benchmark.groupby("fold"):
        config = load_json(PHASE8 / "runs" / fold / "lstm" / "seed_42" / "scalers.json")
        lifetimes = config["training_lifetimes_minutes"]
        if len(lifetimes) != 18 or any(bearing in lifetimes for bearing in data.bearing_id.unique()):
            raise AssertionError(f"{fold}: lifetime benchmark provenance uses an invalid training cohort")
        for row in data.itertuples(index=False):
            age = row.elapsed_seconds / 60
            remaining = [lifetime - age for lifetime in lifetimes.values() if lifetime >= age]
            np.testing.assert_allclose(row.predicted_rul_minutes, np.mean(remaining) if remaining else 0,
                                       rtol=1e-10, atol=1e-9)
            if row.training_bearings_at_risk != len(remaining):
                raise AssertionError(f"{fold}: benchmark risk set count is wrong")


def gain(new, reference):
    return (reference - new) * 100 / reference if reference > 0 else np.nan


def check_benchmark_comparison(table, neural_scores, baseline_scores):
    baseline = baseline_scores.set_index("bearing_id")
    for row in table.itertuples(index=False):
        values = restrict(neural_scores, row)
        if row.scope == "bearing":
            values = values.loc[values.bearing_id.eq(row.group)]
        equal_bearings = values.groupby("bearing_id")[["mae_minutes", "rmse_minutes"]].mean()
        refs = baseline.loc[equal_bearings.index]
        assert_values(row, {"eligible_bearings": len(equal_bearings)})
        expected = {}
        for metric in ("mae", "rmse"):
            key = f"{metric}_minutes"
            new = equal_bearings[key].mean()
            old = refs[key].mean()
            expected.update({f"neural_macro_{key}": new, f"benchmark_macro_{key}": old,
                             f"relative_{metric}_improvement_percent": gain(new, old),
                             f"bearings_with_lower_{metric}": int(equal_bearings[key].lt(refs[key]).sum())})
        assert_values(row, expected)


def check_history(table, historical, neural, evidence):
    keys = ["model", "seed", "bearing_id", "elapsed_seconds"]
    available = neural[keys + ["predicted_rul_minutes", "rul_minutes"]]
    paired = historical.merge(available, on=keys, suffixes=("", "_current"), validate="one_to_one")
    if len(paired) != len(historical):
        raise AssertionError("Historical output contains rows outside the current prediction key set")
    if len(paired):
        archive = ROOT / evidence["source_predictions"].replace("\\", "/")
        if sha256_file(archive) != evidence["source_predictions_sha256"]:
            raise AssertionError("Historical prediction source no longer matches the recorded SHA-256")
        old = pd.read_csv(archive, float_precision="round_trip")
        old = old.assign(bearing_id="XJTU-SY:" + old.bearing_id, elapsed_seconds=60 * old.step)
        originals = historical.merge(old[keys + ["predicted_rul_minutes"]], on=keys, validate="one_to_one")
        if len(originals) != len(historical) or len(historical) != evidence["matched_rows"]:
            raise AssertionError("Historical alignment no longer has the documented archived predictions")
        np.testing.assert_array_equal(originals.historical_prediction_minutes, originals.predicted_rul_minutes)
        for column in ("rul_minutes_current", "historical_rul_minutes"):
            np.testing.assert_allclose(paired[column], paired.rul_minutes, rtol=0, atol=1e-8)
        np.testing.assert_allclose(paired.predicted_rul_minutes, paired.current_prediction_minutes)
    for row in table.itertuples(index=False):
        values = restrict(historical, row)
        if row.scope == "bearing":
            values = values.loc[values.bearing_id.eq(row.group)]
        old = independent(values, "historical_prediction_minutes")
        new = independent(values, "current_prediction_minutes")
        count_checks(row, values)
        expected = {}
        for kind in ("mae", "rmse"):
            key = f"macro_{kind}_minutes"
            expected.update({f"historical_{key}": old[key], f"current_{key}": new[key],
                             f"relative_{kind}_improvement_percent": gain(new[key], old[key])})
        assert_values(row, expected)


def verify(output):
    neural = read(output, "OUTER_TEST_PREDICTIONS.csv")
    benchmark = read(output, "STATISTICAL_BENCHMARK_PREDICTIONS.csv").assign(seed=np.nan)
    historical = read(output, "HISTORICAL_MATCHED_PREDICTIONS.csv")
    both = pd.concat([neural, benchmark], ignore_index=True)
    counts = {}
    for filename, values in (
        ("FINAL_OUTER_TEST_RESULTS.csv", neural), ("DATASET_LEVEL_RESULTS.csv", neural),
        ("OPERATING_CONDITION_RESULTS.csv", neural), ("LATE_LIFE_ERROR_ANALYSIS.csv", both),
        ("PREDICTION_BIAS_ANALYSIS.csv", both),
    ):
        counts[filename] = check_aggregate(output, filename, values)
    bearing_table = read(output, "PER_BEARING_TEST_RESULTS.csv")
    neural_scores = check_per_bearing(bearing_table, neural)
    counts["PER_BEARING_TEST_RESULTS.csv"] = len(neural_scores)
    baseline_table = read(output, "STATISTICAL_BENCHMARK_RESULTS.csv")
    baseline_scores = check_per_bearing(baseline_table.loc[baseline_table.scope.eq("bearing")], benchmark)
    for row in baseline_table.loc[~baseline_table.scope.eq("bearing")].itertuples(index=False):
        values = restrict(benchmark, row)
        assert_values(row, independent(values))
        count_checks(row, values)
    counts["STATISTICAL_BENCHMARK_RESULTS.csv"] = len(baseline_table)
    check_benchmark_predictions(benchmark)
    paired = read(output, "BENCHMARK_NEURAL_COMPARISON.csv")
    check_benchmark_comparison(paired, neural_scores, baseline_scores)
    counts["BENCHMARK_NEURAL_COMPARISON.csv"] = len(paired)
    stability = read(output, "SEED_STABILITY_RESULTS.csv")
    check_seed_table(stability, neural_scores)
    counts["SEED_STABILITY_RESULTS.csv"] = len(stability)
    historical_table = read(output, "HISTORICAL_BASELINE_COMPARISON.csv")
    check_history(historical_table, historical, neural, load_json(output / "HISTORICAL_ALIGNMENT.json"))
    counts["HISTORICAL_BASELINE_COMPARISON.csv"] = len(historical_table)
    atomic_json(output / "METRIC_VERIFICATION.json", {
        "status": "passed", "method": "Independent NumPy residual reductions and per-bearing/seed grouping",
        "checked_metric_rows": counts, "neural_predictions": len(neural), "benchmark_predictions": len(benchmark),
        "historical_matches": len(historical),
        "artifact_sha256": {name: sha256_file(output / name) for name in (
            "OUTER_TEST_PREDICTIONS.csv", "STATISTICAL_BENCHMARK_PREDICTIONS.csv", "HISTORICAL_MATCHED_PREDICTIONS.csv",
            *counts,
        )},
    })
    print(f"Independently verified {sum(counts.values())} metric rows and {len(benchmark)} train-only benchmark predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    verify(parser.parse_args().output)
