"""Build reproducible Phase 9 metrics from matched, saved outer-test predictions."""

import numpy as np
import pandas as pd

from experiments.final_evaluation.train_models import KEY
from experiments.final_evaluation.evaluate_models import IDENTITY, SCORING_KEYS, atomic_csv, atomic_json, load_json
from bearing_rul.evaluation.test_metrics import aggregate, bearing_scores, model_aggregates

RANGES = {
    "rul_le_30": ("Actual RUL ≤30 min", lambda rul: rul.le(30)),
    "rul_le_60": ("Actual RUL ≤60 min", lambda rul: rul.le(60)),
    "rul_le_120": ("Actual RUL ≤120 min", lambda rul: rul.le(120)),
    "rul_gt_500": ("Actual RUL >500 min", lambda rul: rul.gt(500)),
}
SOURCES = ("XJTU-SY", "PRONOSTIA")


def validate_saved(study, index, predictions, benchmark, alignment):
    identity = predictions[[*IDENTITY, "checkpoint_sha256"]].drop_duplicates()
    comparison = identity.merge(index[[*IDENTITY, "checkpoint_sha256"]], how="outer", indicator=True)
    if len(identity) != len(index) or not comparison._merge.eq("both").all():
        raise ValueError("Saved prediction rows do not identify all verified Phase 8 checkpoints")
    if (len(alignment) != 63 or not alignment.status.eq("matched").all()
            or alignment.duplicated(["fold", "seed"]).any()
            or predictions.duplicated([*IDENTITY, "bearing_id", "elapsed_seconds"]).any()
            or benchmark.duplicated(SCORING_KEYS).any()):
        raise ValueError("Scoring alignment or prediction keys are duplicated or incomplete")
    for table in (predictions, benchmark):
        numeric = table[["rul_minutes", "predicted_rul_minutes", "elapsed_seconds"]].to_numpy()
        if (not np.isfinite(numeric).all() or (numeric < 0).any()
                or not table.elapsed_seconds.ge(study.minute * 60).all()
                or not table.elapsed_seconds.mod(60).eq(0).all()):
            raise ValueError("A saved prediction or label violates the frozen scoring policy")
    for fold, data in predictions.groupby("fold", sort=True):
        expected = study.folds[fold]["test"][0]
        if set(data.bearing_id) != {expected}:
            raise ValueError(f"{fold}: predictions include a bearing other than its designated outer bearing")
        truth = benchmark.loc[benchmark.fold.eq(fold), KEY].reset_index(drop=True)
        pd.testing.assert_frame_equal(data[KEY].drop_duplicates().reset_index(drop=True), truth)
        for seed, pair in data.groupby("seed", sort=True):
            expected_windows = alignment.loc[alignment.fold.eq(fold) & alignment.seed.eq(seed), "matched_observations"].item()
            for model, rows in pair.groupby("model"):
                pd.testing.assert_frame_equal(rows[KEY].reset_index(drop=True), truth)
                if len(rows) != expected_windows:
                    raise ValueError(f"{fold}/{model}/{seed} has incomplete matched scoring timestamps")
    if benchmark.bearing_id.nunique() != 21 or predictions.bearing_id.nunique() != 21:
        raise ValueError("The statistical benchmark and both architectures must include all 21 outer bearings")


def seed_stability(scores):
    rows = []
    scopes = (("all", ()), ("dataset", ("dataset_source",)), ("bearing", ("dataset_source", "bearing_id")))
    fields = ("mae_minutes", "rmse_minutes", "prediction_bias_minutes")
    for scope, dimensions in scopes:
        keys = ["model", *dimensions]
        for values, part in scores.groupby(keys):
            row = {"scope": scope, **dict(zip(keys, values))}
            seed_scores = part.groupby("seed")[list(fields)].mean()
            if len(seed_scores) != 3:
                raise ValueError(f"Incomplete three-seed stability sample: {row}")
            row.update(eligible_bearings=part.bearing_id.nunique(), seed_count=len(seed_scores))
            for metric in fields:
                estimates = seed_scores[metric]
                row.update({f"mean_{metric}": estimates.mean(), f"sd_{metric}": estimates.std(ddof=1),
                            f"min_{metric}": estimates.min(), f"max_{metric}": estimates.max()})
                row.update({f"seed_{int(seed)}_{metric}": value for seed, value in estimates.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def split_scopes(frame):
    yield "all", "all", frame
    for source in SOURCES:
        yield "dataset", source, frame.loc[frame.dataset_source.eq(source)]


def late_life(neural_and_baseline):
    rows = []
    for model, data in neural_and_baseline.groupby("model", sort=True):
        seeds = sorted(data.seed.dropna().unique())
        seed_groups = [(None, "three_seed_mean" if len(seeds) else "unseeded", data)]
        seed_groups.extend((int(seed), "single_seed", data.loc[data.seed.eq(seed)]) for seed in seeds)
        for seed, seed_scope, sample in seed_groups:
            for scope, group, scoped in split_scopes(sample):
                for name, (description, selector) in RANGES.items():
                    subset = scoped.loc[selector(scoped.rul_minutes)]
                    rows.append({
                        "model": model, "seed": seed, "seed_scope": seed_scope, "scope": scope,
                        "dataset_source": group, "rul_range": name, "range_label": description,
                        "metric_status": "measured" if len(subset) else "no_eligible_observations",
                        **aggregate(subset),
                    })
    return pd.DataFrame(rows)


def bias_report(all_predictions, per_bearing):
    scopes = [
        ("all", (), all_predictions),
        ("dataset", ("dataset_source",), all_predictions),
        ("condition", ("dataset_source", "condition"), all_predictions),
        ("long_lived", (), all_predictions.loc[(all_predictions.elapsed_seconds / 60 + all_predictions.rul_minutes) > 500]),
    ]
    tables = [model_aggregates(sample, dimensions).assign(scope=scope) for scope, dimensions, sample in scopes]
    bearing = per_bearing.groupby(
        ["model", "dataset_source", "condition", "bearing_id", "recorded_lifetime_minutes"], as_index=False,
    ).agg(
        macro_mae_minutes=("mae_minutes", "mean"), macro_rmse_minutes=("rmse_minutes", "mean"),
        macro_bias_minutes=("prediction_bias_minutes", "mean"),
        macro_underprediction_fraction=("underprediction_fraction", "mean"),
        macro_overprediction_fraction=("overprediction_fraction", "mean"),
        unique_observations=("window_count", "first"), evaluated_predictions=("window_count", "sum"),
    ).assign(scope="bearing", eligible_bearings=1)
    bearing["seed_scope"] = np.where(bearing.model.eq("lifetime_baseline"), "unseeded", "three_seed_mean")
    table = pd.concat([*tables, bearing], ignore_index=True)
    return table.assign(mean_signed_error_minutes=table.macro_bias_minutes)


def relative(new, reference):
    return (reference - new) / reference * 100 if reference > 0 else None


def benchmark_comparison(neural_scores, benchmark_scores):
    base = benchmark_scores[["bearing_id", "mae_minutes", "rmse_minutes"]].rename(
        columns={"mae_minutes": "benchmark_mae_minutes", "rmse_minutes": "benchmark_rmse_minutes"},
    )
    match = neural_scores.merge(base, on="bearing_id", validate="many_to_one")
    rows = []
    for model, model_rows in match.groupby("model"):
        samples = [(None, "three_seed_mean", model_rows)]
        samples.extend((int(seed), "single_seed", part) for seed, part in model_rows.groupby("seed"))
        for seed, seed_scope, sample in samples:
            averaged = sample.groupby(["bearing_id", "dataset_source"], as_index=False)[
                ["mae_minutes", "rmse_minutes", "benchmark_mae_minutes", "benchmark_rmse_minutes"]
            ].mean()
            scopes = list(split_scopes(averaged))
            scopes.extend(("bearing", bearing, part) for bearing, part in averaged.groupby("bearing_id"))
            for scope, group, part in scopes:
                mae, rmse, bmae, brmse = part[[
                    "mae_minutes", "rmse_minutes", "benchmark_mae_minutes", "benchmark_rmse_minutes"
                ]].mean()
                rows.append({
                    "model": model, "seed": seed, "seed_scope": seed_scope, "scope": scope, "group": group,
                    "dataset_source": group if scope == "dataset" else part.dataset_source.iloc[0] if scope == "bearing" else "all",
                    "eligible_bearings": len(part), "neural_macro_mae_minutes": mae, "neural_macro_rmse_minutes": rmse,
                    "benchmark_macro_mae_minutes": bmae, "benchmark_macro_rmse_minutes": brmse,
                    "relative_mae_improvement_percent": relative(mae, bmae),
                    "relative_rmse_improvement_percent": relative(rmse, brmse),
                    "bearings_with_lower_mae": int(part.mae_minutes.lt(part.benchmark_mae_minutes).sum()),
                    "bearings_with_lower_rmse": int(part.rmse_minutes.lt(part.benchmark_rmse_minutes).sum()),
                })
    return pd.DataFrame(rows)


def historical_comparison(matched):
    columns = [
        "model", "seed", "seed_scope", "scope", "group", "eligible_bearings", "unique_observations",
        "evaluated_predictions", "historical_macro_mae_minutes", "current_macro_mae_minutes",
        "historical_macro_rmse_minutes", "current_macro_rmse_minutes", "relative_mae_improvement_percent",
        "relative_rmse_improvement_percent",
    ]
    rows = []
    for model, model_rows in matched.groupby("model"):
        seed_scope = "three_seed_mean" if model_rows.seed.nunique() == 3 else "available_seed_mean"
        samples = [(None, seed_scope, model_rows)]
        samples.extend((int(seed), "single_seed", part) for seed, part in model_rows.groupby("seed"))
        for seed, seed_scope, part in samples:
            scopes = [("matched_xjtu", "XJTU-SY", part)]
            scopes.extend(("bearing", bearing, sub) for bearing, sub in part.groupby("bearing_id"))
            for scope, group, comparison in scopes:
                old = aggregate(comparison.assign(predicted_rul_minutes=comparison.historical_prediction_minutes))
                new = aggregate(comparison.assign(predicted_rul_minutes=comparison.current_prediction_minutes))
                rows.append({
                    "model": model, "seed": seed, "seed_scope": seed_scope, "scope": scope, "group": group,
                    **{key: new[key] for key in ("eligible_bearings", "unique_observations", "evaluated_predictions")},
                    "historical_macro_mae_minutes": old["macro_mae_minutes"], "current_macro_mae_minutes": new["macro_mae_minutes"],
                    "historical_macro_rmse_minutes": old["macro_rmse_minutes"],
                    "current_macro_rmse_minutes": new["macro_rmse_minutes"],
                    "relative_mae_improvement_percent": relative(new["macro_mae_minutes"], old["macro_mae_minutes"]),
                    "relative_rmse_improvement_percent": relative(new["macro_rmse_minutes"], old["macro_rmse_minutes"]),
                })
    return pd.DataFrame(rows, columns=columns)


def summarize(output, study, index):
    from experiments.final_evaluation.plot_results import make_figures

    neural = pd.read_csv(output / "OUTER_TEST_PREDICTIONS.csv", float_precision="round_trip")
    benchmark = pd.read_csv(output / "STATISTICAL_BENCHMARK_PREDICTIONS.csv", float_precision="round_trip")
    alignment = pd.read_csv(output / "SCORING_ALIGNMENT.csv", float_precision="round_trip")
    validate_saved(study, index, neural, benchmark, alignment)
    benchmark = benchmark.assign(seed=np.nan)
    both = pd.concat([neural, benchmark], ignore_index=True)
    per_neural = pd.concat([
        bearing_scores(part).assign(model=model) for model, part in neural.groupby("model")
    ], ignore_index=True)
    per_base = bearing_scores(benchmark).assign(model="lifetime_baseline")
    per_bearing = pd.concat([per_neural, per_base], ignore_index=True)
    overall = model_aggregates(neural)
    dataset = model_aggregates(neural, ("dataset_source",))
    conditions = model_aggregates(neural, ("dataset_source", "condition"))
    operating = neural[["dataset_source", "condition", "speed_rpm", "load_n"]].drop_duplicates()
    conditions = conditions.merge(operating, on=["dataset_source", "condition"], validate="many_to_one")
    stability = seed_stability(per_neural)
    late = late_life(both)
    bias = bias_report(both, per_bearing)
    benchmark_table = pd.concat([
        model_aggregates(benchmark).assign(scope="all"),
        model_aggregates(benchmark, ("dataset_source",)).assign(scope="dataset"),
        per_base.assign(scope="bearing", seed_scope="unseeded"),
    ], ignore_index=True)
    paired_benchmark = benchmark_comparison(per_neural, per_base)
    historical_evidence = load_json(output / "HISTORICAL_ALIGNMENT.json")
    historical = historical_comparison(
        pd.read_csv(output / "HISTORICAL_MATCHED_PREDICTIONS.csv", float_precision="round_trip"),
    )
    tables = {
        "FINAL_OUTER_TEST_RESULTS.csv": overall, "PER_BEARING_TEST_RESULTS.csv": per_neural,
        "DATASET_LEVEL_RESULTS.csv": dataset, "OPERATING_CONDITION_RESULTS.csv": conditions,
        "SEED_STABILITY_RESULTS.csv": stability, "STATISTICAL_BENCHMARK_RESULTS.csv": benchmark_table,
        "BENCHMARK_NEURAL_COMPARISON.csv": paired_benchmark, "LATE_LIFE_ERROR_ANALYSIS.csv": late,
        "PREDICTION_BIAS_ANALYSIS.csv": bias, "HISTORICAL_BASELINE_COMPARISON.csv": historical,
    }
    for path, data in tables.items():
        atomic_csv(data, output / path)

    def records(frame):
        # Pandas floating NaNs represent inapplicable table fields, serialized here as JSON null.
        return frame.astype(object).where(pd.notna(frame), None).to_dict("records")

    means = stability.loc[stability.scope.eq("bearing")]
    extremes = {}
    for model, part in means.groupby("model"):
        extremes[model] = records(part.loc[
            [part.mean_mae_minutes.idxmin(), part.mean_mae_minutes.idxmax()],
            ["bearing_id", "dataset_source", "mean_mae_minutes", "mean_rmse_minutes", "sd_mae_minutes"],
        ])
    atomic_json(output / "FINAL_RESULTS_SUMMARY.json", {
        "protocol": "phase9_fixed_integrated_lobo_direct_rul_v1", "status": "complete",
        "scientific_status": "development-informed outer evaluation on the existing laboratory cohort",
        "rul_unit": "minutes", "checkpoint_count": 126, "bearings": 21, "seeds": study.seeds,
        "minimum_scoring_minute": study.minute, "matched_fold_seed_pairs": len(alignment),
        "unique_scored_observations": len(benchmark), "neural_predictions": len(neural),
        "benchmark_windows_without_lifetime_support": int(benchmark.training_bearings_at_risk.eq(0).sum()),
        "dataset_sha256": study.plan["dataset_sha256"], "lobo_sha256": study.plan["lobo_sha256"],
        "plan_sha256": study.plan_hash, "feature_registry_sha256": study.plan["feature_registry_sha256"],
        "overall": records(overall.loc[overall.seed_scope.eq("three_seed_mean")]),
        "dataset_results": records(dataset.loc[dataset.seed_scope.eq("three_seed_mean")]),
        "seed_stability": records(stability.loc[stability.scope.eq("all")]),
        "bearing_extremes_best_then_worst": extremes,
        "statistical_benchmark": records(benchmark_table.loc[benchmark_table.scope.isin(("all", "dataset"))]),
        "benchmark_comparison": records(paired_benchmark.loc[
            paired_benchmark.seed_scope.eq("three_seed_mean") & paired_benchmark.scope.isin(("all", "dataset"))
        ]),
        "historical_alignment": historical_evidence,
        "historical_comparison": records(historical.loc[
            historical.scope.eq("matched_xjtu") & historical.seed.isna()
        ]),
    })
    atomic_json(output / "DASHBOARD_DATA_CONTRACT.json", {
        "version": 1, "protocol": "phase9_fixed_integrated_lobo_direct_rul_v1", "rul_unit": "minutes",
        "csv_encoding": "UTF-8", "primary_seed_scope": "three_seed_mean", "unseeded_model": "lifetime_baseline",
        "models": ["lstm", "gru"], "seeds": study.seeds, "outer_folds": len(study.folds),
        "files": {
            "summary": "FINAL_RESULTS_SUMMARY.json",
            "overall": "FINAL_OUTER_TEST_RESULTS.csv", "dataset": "DATASET_LEVEL_RESULTS.csv",
            "condition": "OPERATING_CONDITION_RESULTS.csv", "per_bearing": "PER_BEARING_TEST_RESULTS.csv",
            "neural_timeseries": "OUTER_TEST_PREDICTIONS.csv", "benchmark_timeseries": "STATISTICAL_BENCHMARK_PREDICTIONS.csv",
            "benchmark": "STATISTICAL_BENCHMARK_RESULTS.csv", "benchmark_comparison": "BENCHMARK_NEURAL_COMPARISON.csv",
            "seed_stability": "SEED_STABILITY_RESULTS.csv", "ranges": "LATE_LIFE_ERROR_ANALYSIS.csv",
            "bias": "PREDICTION_BIAS_ANALYSIS.csv", "historical_comparison": "HISTORICAL_BASELINE_COMPARISON.csv",
            "alignment": "SCORING_ALIGNMENT.csv", "verification": "METRIC_VERIFICATION.json",
        },
        "neural_timeseries_key": ["fold", "model", "seed", "bearing_id", "elapsed_seconds"],
        "benchmark_timeseries_key": ["fold", "bearing_id", "elapsed_seconds"],
        "metric_columns_minutes": ["macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes",
                                   "pooled_mae_minutes", "pooled_rmse_minutes", "pooled_bias_minutes"],
        "aggregation": "Use macro fields as primary, with per-bearing errors weighted equally and all three seeds. "
                       "Macro RMSE is the mean of per-bearing RMSEs. Use pooled fields as secondary.",
        "missing_values": "A blank seed identifies a summary or unseeded result. The seed_scope field disambiguates. "
                          "A blank range metric with zero eligible observations is inapplicable.",
        "integration_status": "Tables are ready for a Phase 10 reader. The current dashboard still reads the "
                              "historical artifact schema and was left in place.",
    })
    make_figures(output, neural, benchmark, overall, dataset, per_neural, late, benchmark_table, historical)
    print("Saved outer, seed, source, condition, bias, late-life, benchmark and historical result tables.", flush=True)
