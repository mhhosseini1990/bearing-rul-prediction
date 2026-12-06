"""Streamlit views for the integrated bearing RUL research workspace."""
from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from bearing_rul.features.fixed_features import FEATURE_GROUPS, FEATURE_NAMES, FEATURE_SET_SHA256, FEATURE_SET_VERSION
from bearing_rul.maintenance import CostScenario, ReplayPolicy, replay_strategies
from dashboard.artifact_io import (
    DEMO_ATOL, DEMO_RTOL, comparison_rows, file_version, json_file, live_forward,
    raw_snapshot_path, read_checkpoint, read_evaluation, read_features, read_snapshot, within,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data/processed/phase_1_4"
PHASE8 = ROOT / "outputs/phase_8"
PHASE10 = ROOT / "outputs/phase_10"
HISTORICAL = ROOT / "outputs/final/model/fixed48_direct_final"
LIFE_HISTORY = ROOT / "outputs/final/maintenance_replay"
COLORS = {"LSTM": "#21618C", "GRU": "#AC4C2B", "Lifetime benchmark": "#626C78",
          "Actual RUL": "#16263C"}
MODEL_NAMES = {"lstm": "LSTM", "gru": "GRU", "lifetime_baseline": "Lifetime benchmark"}
METRIC_NAMES = {
    "macro_mae_minutes": "Bearing-macro MAE (min)", "macro_rmse_minutes": "Mean bearing RMSE (min)",
    "macro_bias_minutes": "Bearing-macro bias (min)", "mae_minutes": "MAE (min)", "rmse_minutes": "RMSE (min)",
    "prediction_bias_minutes": "Signed bias (min)",
}


@st.cache_data(show_spinner=False)
def cached_evaluation(root, version):
    return read_evaluation(root)


@st.cache_data(show_spinner=False)
def _csv(path, version):
    return pd.read_csv(path, float_precision="round_trip")


@st.cache_data(show_spinner=False)
def _json(path, version):
    return json_file(path)


@st.cache_data(show_spinner=False)
def _features(directory, version):
    return read_features(directory)


@st.cache_data(show_spinner=False, max_entries=32)
def _snapshot(path, version, source, samples):
    return read_snapshot(path, source, samples)


@st.cache_resource(show_spinner=False, max_entries=12)
def _checkpoint(phase8, entry, plan, version):
    return read_checkpoint(phase8, entry, plan)


@st.cache_data(show_spinner=False)
def _historical(root, version):
    from dashboard.results import discover_results
    return discover_results(root)


def directory_version(root):
    return tuple((path.name, file_version(path)) for path in sorted(root.iterdir()) if path.is_file()) if root.is_dir() else ()


def table_file(path, *, optional=False, required=()):
    try:
        frame = _csv(path, file_version(path))
        missing = set(required) - set(frame)
        if missing:
            raise ValueError(f"{path.name} lacks {', '.join(sorted(missing))}")
        return frame
    except (OSError, ValueError, TypeError) as exc:
        if not optional:
            st.warning(f"Saved table unavailable · {path.name}. {exc}")
        return pd.DataFrame()


def document(path, *, optional=False):
    try:
        result = _json(path, file_version(path))
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result
    except (OSError, ValueError, TypeError) as exc:
        if not optional:
            st.warning(f"Saved metadata unavailable · {path.name}. {exc}")
        return {}


def feature_frame():
    try:
        meta = _json(FEATURES / "dataset.json", file_version(FEATURES / "dataset.json"))
        path = within(FEATURES, meta["matrix"])
        return _features(FEATURES, (file_version(FEATURES / "dataset.json"), file_version(path)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f"Integrated feature observations are unavailable. {exc}")
        return pd.DataFrame(), {}


def required_table(tables, name):
    frame = tables.get(name)
    if frame is None:
        st.warning(f"The verified {name.replace('_', ' ')} table is unavailable.")
        return pd.DataFrame()
    return frame


def chart(fig, key, *, height=380):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=12, r=12, t=30, b=24),
        font=dict(color="#1b2b42", family="Arial, sans-serif"), legend=dict(orientation="h"),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    fig.update_xaxes(gridcolor="#e8eef5")
    fig.update_yaxes(gridcolor="#e8eef5", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def shown(frame):
    frame = frame.rename(columns={**METRIC_NAMES, "dataset_source": "Dataset", "bearing_id": "Bearing",
                                   "condition": "Condition", "model": "Model", "seed": "Seed"})
    return frame.assign(Model=frame.Model.map(MODEL_NAMES).fillna(frame.Model)) if "Model" in frame else frame


def results_table(frame, columns, **kwargs):
    selected = shown(frame.loc[:, [col for col in columns if col in frame]]).round(3)
    labels = {
        "eligible_bearings": "Eligible bearings", "unique_observations": "Scoring observations",
        "window_count": "Scoring observations", "recorded_lifetime_minutes": "Recorded lifetime (min)",
        "mean_mae_minutes": "Mean MAE (min)", "mean_rmse_minutes": "Mean RMSE (min)",
        "sd_mae_minutes": "MAE SD (min)", "sd_rmse_minutes": "RMSE SD (min)",
        "range_label": "Actual RUL range", "bearings_with_lower_mae": "Bearings with lower MAE",
        "bearings_with_lower_rmse": "Bearings with lower RMSE",
        "relative_mae_improvement_percent": "Relative MAE improvement (%)",
    }
    kwargs.setdefault("column_config", labels)
    st.dataframe(selected, hide_index=True, width="stretch", **kwargs)


def paired_metric_chart(frame, *, category, metric, key):
    values = shown(frame)
    plotted_metric = METRIC_NAMES.get(metric, metric)
    fig = px.bar(values, x=category, y=plotted_metric, color="Model", barmode="group",
                 color_discrete_map=COLORS, category_orders={"Model": list(MODEL_NAMES.values())})
    chart(fig, key)


def frame_picker(frame, key, *, with_condition=False):
    cols = st.columns(3 if with_condition else 2)
    source = cols[0].selectbox("Dataset source", sorted(frame.dataset_source.unique()), key=f"{key}_source")
    subset = frame.loc[frame.dataset_source.eq(source)]
    condition_key = "all"
    if with_condition:
        condition_key = cols[1].selectbox("Operating condition", sorted(subset.condition.unique()),
                                          key=f"{key}_condition_{source}")
        subset = subset.loc[subset.condition.eq(condition_key)]
    bearing = cols[-1].selectbox("Bearing", sorted(subset.bearing_id.unique()),
                                 key=f"{key}_bearing_{source}_{condition_key}")
    return subset.loc[subset.bearing_id.eq(bearing)]


def observed_time(rows, key):
    times = sorted(rows.elapsed_seconds.unique())
    elapsed = st.selectbox("Observation elapsed time", times,
                           format_func=lambda value: f"{value / 60:g} min", key=key)
    return rows.loc[rows.elapsed_seconds.eq(elapsed)].iloc[0]


def verified_results(tables):
    overall = required_table(tables, "overall")
    benchmark = required_table(tables, "benchmark")
    if overall.empty:
        return pd.DataFrame()
    neural = overall.loc[overall.seed_scope.eq("three_seed_mean")]
    return pd.concat([neural, benchmark.loc[benchmark.scope.eq("all")]], ignore_index=True) if len(benchmark) else neural


def overview(tables, summary, phase9):
    st.title("Rolling bearing remaining useful life")
    st.write("Estimate the remaining recorded life of rolling bearings from causal vibration sequences and compare "
             "LSTM, GRU and a train-only lifetime benchmark.")
    if summary:
        first = st.columns(4)
        first[0].metric("Eligible bearings", summary["bearings"])
        manifest = table_file(FEATURES / "DATASET_MANIFEST.csv", optional=True,
                              required=("training_eligible", "retained_snapshot_count"))
        retained = int(manifest.loc[manifest.training_eligible.eq(True), "retained_snapshot_count"].sum()) if len(manifest) else "Unavailable"
        first[1].metric("Retained observations", f"{retained:,}" if isinstance(retained, int) else retained)
        first[2].metric("Fixed features", len(FEATURE_NAMES))
        first[3].metric("Verified checkpoints", summary["checkpoint_count"])
        second = st.columns(4)
        second[0].metric("LOBO folds", summary["matched_fold_seed_pairs"] // len(summary["seeds"]))
        second[1].metric("Training seeds", len(summary["seeds"]))
        second[2].metric("Outer-test predictions", f"{summary['neural_predictions']:,}")
        verified = document(PHASE10 / "DASHBOARD_VERIFICATION.json", optional=True)
        count = verified.get("automated_tests_passed") if verified.get("status") == "passed" else None
        if count is None:
            report = phase9 / "PHASE_9_FINAL_EVALUATION_REPORT.txt"
            evidence = re.search(r"All (\d+) repository tests passed", report.read_text(encoding="utf-8-sig")) if report.is_file() else None
            count = int(evidence.group(1)) if evidence else None
        second[3].metric("Automated tests passed", count if count is not None else "Unavailable")
        st.caption("XJTU-SY and PRONOSTIA · integrated fixed48 run histories.")
    else:
        st.warning("The verified Phase 9 overview is unavailable. Check the local result files.")
    st.subheader("Outer-test error")
    view = verified_results(tables)
    if not view.empty:
        results_table(view, ["model", "eligible_bearings", "macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes"])
        metric = view.melt(id_vars="model", value_vars=["macro_mae_minutes", "macro_rmse_minutes"],
                           var_name="Measure", value_name="Error (min)")
        metric["Measure"] = metric.Measure.map(METRIC_NAMES)
        chart(px.bar(shown(metric), x="Model", y="Error (min)", color="Measure", barmode="group",
                     color_discrete_sequence=["#21618C", "#507E73"]), "overview_outer")
    st.markdown("**Training** fits on each fold’s training bearings. **Validation** selects that fold’s checkpoint. "
                "**Outer test** evaluates the reserved bearing using the saved checkpoint and scalers.")


def dataset_explorer():
    st.title("Dataset explorer")
    manifest = table_file(FEATURES / "DATASET_MANIFEST.csv", required=(
        "dataset_source", "bearing_id", "condition", "training_eligible", "original_snapshot_count",
        "retained_snapshot_count", "recorded_lifetime_minutes", "recording_interval_seconds",
        "speed_rpm", "load_n", "failure_endpoint_status",
    ))
    if manifest.empty:
        return
    eligible = manifest.loc[manifest.training_eligible.eq(True)]
    if eligible.empty:
        st.warning("The saved manifest contains no eligible bearing histories.")
        return
    row = frame_picker(eligible, "dataset", with_condition=True).iloc[0]
    metrics = st.columns(4)
    metrics[0].metric("Original observations", int(row.original_snapshot_count))
    metrics[1].metric("Retained observations", int(row.retained_snapshot_count))
    metrics[2].metric("Recorded lifetime", f"{row.recorded_lifetime_minutes:,.2f} min")
    metrics[3].metric("Original interval", f"{row.recording_interval_seconds:g} s")
    st.caption(f"{row.speed_rpm:,.0f} rpm · {row.load_n:,.0f} N · Endpoint status: "
               f"{row.failure_endpoint_status.replace('_', ' ')}")
    frame, meta = feature_frame()
    if frame.empty:
        return
    samples, frequency, step = meta["input_samples"], meta["sampling_frequency_hz"], meta["sequence_step_seconds"]
    st.write(f"The model uses {samples:,} samples per channel at {frequency:,} Hz "
             f"({samples / frequency:.2f} seconds per observation), on a {step}-second grid. XJTU-SY contributes "
             f"the first {samples:,} samples of each retained snapshot. PRONOSTIA contributes every sixth "
             "recording, using its full snapshot. The endpoint remains the terminal original observation.")
    rows = frame.loc[frame.bearing_id.eq(row.bearing_id)]
    if rows.empty:
        st.warning("No saved features are available for this bearing.")
        return
    feature = st.selectbox("Feature trajectory", FEATURE_NAMES, key="dataset_feature")
    plot = rows.assign(elapsed_minutes=rows.elapsed_seconds / 60)
    chart(px.line(plot, x="elapsed_minutes", y=feature, labels={"elapsed_minutes": "Elapsed time (min)"},
                  title=feature), "dataset_feature_chart")
    with st.expander("Inspect a raw vibration snapshot"):
        record = observed_time(rows, f"waveform_{row.bearing_id}")
        if st.button("Load vibration", key=f"load_vibration_{row.bearing_id}"):
            try:
                path = raw_snapshot_path(ROOT, record)
                signal = _snapshot(path, file_version(path), record.dataset_source, samples)
                waveform = pd.DataFrame(signal, columns=["Horizontal", "Vertical"])
                waveform["Snapshot time (ms)"] = np.arange(len(signal)) * 1000 / frequency
                st.caption(f"{record.snapshot_file} · retained samples per channel")
                chart(px.line(waveform, x="Snapshot time (ms)", y=["Horizontal", "Vertical"],
                              labels={"value": "Acceleration (g)", "variable": "Channel"}), "raw_vibration")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.info(f"Raw vibration is unavailable for this snapshot. {exc}")


def feature_explorer():
    st.title("Features and RUL labels")
    labels = {"dwt": "DWT", "wpt": "WPT", "time": "Time-domain", "frequency": "Frequency-domain"}
    for column, (family, names) in zip(st.columns(4), FEATURE_GROUPS.items()):
        column.metric(labels[family], len(names))
    with st.expander(f"Ordered registry · {FEATURE_SET_VERSION}"):
        st.code(FEATURE_SET_SHA256, language=None)
        st.dataframe(pd.DataFrame(
            ((labels[family], feature) for family, names in FEATURE_GROUPS.items() for feature in names),
            columns=["Family", "Feature"],
        ), width="stretch", hide_index=True)
    data, _ = feature_frame()
    if data.empty:
        return
    rows = frame_picker(data, "label")
    row = observed_time(rows, f"label_time_{rows.bearing_id.iloc[0]}")
    st.subheader("Recorded RUL label")
    observed, endpoint, rul = row.elapsed_seconds / 60, row.failure_elapsed_seconds / 60, row.rul_minutes
    if not np.isclose(endpoint - observed, rul, rtol=0, atol=1e-8):
        st.error("The stored label differs from the recorded endpoint calculation.")
        return
    a, b, c = st.columns(3)
    a.metric("Original endpoint", f"{endpoint:,.3f} min")
    b.metric("Current elapsed time", f"{observed:,.3f} min")
    c.metric("Stored RUL", f"{rul:,.3f} min")
    st.caption(f"Recorded RUL = ({row.failure_elapsed_seconds:g} s − {row.elapsed_seconds:g} s) ÷ 60. "
               f"Snapshot {row.snapshot_file}.")
    st.dataframe(pd.DataFrame({"Feature": FEATURE_NAMES, "Stored value": row.loc[list(FEATURE_NAMES)].to_numpy(float)}),
                 width="stretch", hide_index=True)


def training_view():
    st.title("Training and methodology")
    index = table_file(PHASE8 / "CHECKPOINT_INDEX.csv",
                       required=("fold", "model", "seed", "checkpoint", "best_step", "sampler"))
    plan = document(PHASE8 / "RUN_CONFIG.json").get("plan", {})
    if index.empty or not {"folds", "models", "budget", "sampler"} <= set(plan):
        return
    filters = st.columns(3)
    fold = filters[0].selectbox("LOBO fold", sorted(plan["folds"]), key="training_fold")
    model = filters[1].selectbox("Model", sorted(plan["models"]), format_func=MODEL_NAMES.get, key="training_model")
    seed = filters[2].selectbox("Seed", sorted(index.seed.unique()), key="training_seed")
    split = plan["folds"][fold]
    groups = {"train": "Training", "val": "Validation", "test": "Outer test"}
    split_rows = pd.DataFrame(
        [{"Bearing": bearing, "Partition": groups[part]} for part in groups for bearing in split[part]]
    )
    fig = px.bar(split_rows.groupby("Partition", sort=False).size().rename("Bearings").reset_index(),
                 y="Partition", x="Bearings", color="Partition", orientation="h",
                 color_discrete_sequence=["#21618C", "#478175", "#AC4C2B"], text="Bearings")
    chart(fig, "split", height=230)
    with st.expander(f"{fold} bearing assignments and complete fold list"):
        st.dataframe(split_rows, width="stretch", hide_index=True)
        st.dataframe(pd.DataFrame([
            {"Fold": name, "Training bearings": len(parts["train"]), "Validation bearings": ", ".join(parts["val"]),
             "Outer bearing": parts["test"][0]} for name, parts in plan["folds"].items()
        ]), width="stretch", hide_index=True)
    config = plan["models"][model]
    settings = pd.DataFrame.from_dict({
        "Recurrent layers": config["num_layers"], "Hidden size": config["hidden_size"],
        "Sequence length": config["sequence_length"], "Output": config["output_activation"],
        "Optimizer": config["optimizer"], "Learning rate": config["learning_rate"], "Weight decay": config["weight_decay"],
        "Batch size": config["batch_size"], "Loss": config["loss"], "Smooth L1 beta": config["beta"],
        "Gradient clip": config["gradient_clip"], "Optimizer steps": plan["budget"]["maximum_steps"],
        "Validation interval (steps)": plan["budget"]["evaluation_steps"]
    }, orient="index", columns=["Setting"])
    st.dataframe(settings.astype(str), width="stretch")
    st.caption(f"Strategy {plan['sampler']} gives each training bearing equal sampling probability. Feature "
               "standardization and the target scale come from training rows only. Checkpoints minimize the mean "
               "of the two validation-bearing MAEs.")
    run = index.loc[index.fold.eq(fold) & index.model.eq(model) & index.seed.eq(seed)]
    if len(run) != 1:
        st.warning("The selected checkpoint is unavailable or duplicated.")
        return
    chosen = run.iloc[0]
    st.code(chosen.checkpoint, language=None)
    st.metric("Selected checkpoint step", int(chosen.best_step))
    try:
        folder = within(PHASE8, chosen.checkpoint).parent
    except ValueError as exc:
        st.warning(str(exc))
        return
    columns = ["step", "training_sampled_mae_minutes", "validation_macro_mae_minutes",
               "training_sampled_loss", "validation_loss"]
    history = table_file(folder / "history.csv", required=columns)
    if not history.empty:
        for key, fields, ylabel in (
            ("training_mae", columns[1:3], "MAE (min)"),
            ("training_loss", columns[3:], config["loss"] + " (scaled target)"),
        ):
            plotted = history.rename(columns={fields[0]: "Sampled training", fields[1]: "Fold-local validation"})
            fig = px.line(plotted, x="step", y=["Sampled training", "Fold-local validation"],
                          labels={"step": "Optimizer step", "value": ylabel, "variable": "Split"},
                          color_discrete_sequence=["#21618C", "#AC4C2B"])
            fig.add_vline(x=int(chosen.best_step), line_dash="dot", line_color="#626C78")
            chart(fig, key)


def model_comparison(tables):
    st.title("Final model comparison")
    st.caption("Matched outer-test timestamps from minute 29. Primary metrics weight each bearing equally "
               "and use all three seeds. RMSE is averaged across bearings.")
    overall_tab, source_tab, history_tab, seed_tab = st.tabs(
        ["Overall and benchmark", "Datasets and conditions", "Historical comparison", "Seed variability"],
    )
    with overall_tab:
        view = verified_results(tables)
        if len(view):
            results_table(view, ["model", "eligible_bearings", "unique_observations",
                                 "macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes"])
            series = view.melt(id_vars="model", value_vars=["macro_mae_minutes", "macro_rmse_minutes"],
                               var_name="Measure", value_name="Error (min)")
            series["Measure"] = series.Measure.map(METRIC_NAMES)
            paired_metric_chart(series, category="Measure", metric="Error (min)", key="final_models")
        paired = required_table(tables, "benchmark_comparison")
        if len(paired):
            st.subheader("Bearing-level benchmark comparison")
            results_table(paired.loc[paired.scope.eq("all") & paired.seed_scope.eq("three_seed_mean")],
                          ["model", "eligible_bearings", "bearings_with_lower_mae", "bearings_with_lower_rmse",
                           "relative_mae_improvement_percent"])
    with source_tab:
        dataset = required_table(tables, "dataset")
        benchmark = tables.get("benchmark", pd.DataFrame())
        if len(dataset):
            dataset = dataset.loc[dataset.seed_scope.eq("three_seed_mean")]
            if len(benchmark):
                dataset = pd.concat([dataset, benchmark.loc[benchmark.scope.eq("dataset")]], ignore_index=True)
            paired_metric_chart(dataset, category="Dataset", metric="macro_mae_minutes", key="dataset_metrics")
            results_table(dataset, ["dataset_source", "model", "eligible_bearings", "macro_mae_minutes",
                                    "macro_rmse_minutes", "macro_bias_minutes"])
        conditions = required_table(tables, "condition")
        if len(conditions):
            st.subheader("Operating conditions")
            source = st.selectbox("Dataset for condition results", sorted(conditions.dataset_source.unique()),
                                  key="condition_results_source")
            conditions = conditions.loc[conditions.dataset_source.eq(source) & conditions.seed_scope.eq("three_seed_mean")]
            paired_metric_chart(conditions, category="Condition", metric="macro_mae_minutes", key="condition_metrics")
            results_table(conditions, ["condition", "model", "eligible_bearings", "speed_rpm", "load_n",
                                       "macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes"])
    with history_tab:
        history = required_table(tables, "historical_comparison")
        if len(history):
            matched = history.loc[history.scope.eq("matched_xjtu") & history.seed_scope.eq("three_seed_mean")]
            st.caption("Matched XJTU-SY bearings, seeds and timestamps. The training cohort, signal duration "
                       "and split design changed between protocols.")
            if len(matched):
                paired = matched.rename(columns={"historical_macro_mae_minutes": "Original XJTU-SY protocol",
                                                  "current_macro_mae_minutes": "Integrated protocol"})
                plot = paired.melt(id_vars="model", value_vars=["Original XJTU-SY protocol", "Integrated protocol"],
                                   var_name="Protocol", value_name="MAE (min)")
                chart(px.bar(shown(plot), x="Model", y="MAE (min)", color="Protocol", barmode="group",
                             color_discrete_sequence=["#626C78", "#21618C"]), "matched_historical")
                results_table(matched, ["model", "eligible_bearings", "unique_observations",
                                        "historical_macro_mae_minutes", "current_macro_mae_minutes",
                                        "historical_macro_rmse_minutes", "current_macro_rmse_minutes",
                                        "relative_mae_improvement_percent"])
            else:
                st.info("A complete three-seed historical match is unavailable.")
        elif "historical_comparison" in tables:
            st.info("No historical predictions could be matched on the saved scoring keys.")
    with seed_tab:
        seed_results(tables)


def seed_results(tables):
    overall = required_table(tables, "overall")
    stability = required_table(tables, "seed_stability")
    if len(overall):
        individual = shown(overall.loc[overall.seed_scope.eq("single_seed")])
        individual["Seed"] = individual.Seed.astype(int).astype(str)
        chart(px.line(individual.sort_values("Seed"), x="Seed", y=METRIC_NAMES["macro_mae_minutes"],
                      color="Model", markers=True, color_discrete_map=COLORS), "seed_variability")
        results_table(overall.loc[overall.seed_scope.eq("single_seed")], ["model", "seed", "macro_mae_minutes",
                                                                        "macro_rmse_minutes", "macro_bias_minutes"])
    if len(stability):
        results_table(stability.loc[stability.scope.eq("all")],
                      ["model", "seed_count", "mean_mae_minutes", "sd_mae_minutes", "min_mae_minutes",
                       "max_mae_minutes", "mean_rmse_minutes", "sd_rmse_minutes", "min_rmse_minutes", "max_rmse_minutes"])
        st.caption("Seed variability describes repeated training on the same bearing cohort.")


def prediction_view(tables, *, embedded=False):
    if not embedded:
        st.title("Bearing prediction explorer")
    predictions = required_table(tables, "neural_timeseries")
    benchmark = required_table(tables, "benchmark_timeseries")
    if predictions.empty or benchmark.empty:
        return
    bearing = frame_picker(predictions, "prediction").bearing_id.iloc[0]
    filters = st.columns(2)
    seed = filters[0].selectbox("Seed", sorted(predictions.seed.unique()), key="prediction_seed")
    selection = filters[1].selectbox("Model view", ("Side by side", "LSTM", "GRU"), key="prediction_model")
    try:
        view = comparison_rows(predictions, benchmark, bearing, seed).rename(columns={"rul_minutes": "Actual RUL"})
    except ValueError as exc:
        st.error(str(exc))
        return
    view["Elapsed time (min)"] = view.elapsed_seconds / 60
    models = ("LSTM", "GRU") if selection == "Side by side" else (selection,)
    st.caption(f"{bearing} · {len(view):,} matched scoring timestamps · {view['Elapsed time (min)'].min():g}–"
               f"{view['Elapsed time (min)'].max():g} min elapsed")
    selected_columns = ["Actual RUL", "Lifetime benchmark", *models]
    y_max = 1.05 * float(view[selected_columns].to_numpy().max())
    for column, model in zip(st.columns(len(models)), models):
        with column:
            fig = px.line(view, x="Elapsed time (min)", y=["Actual RUL", model, "Lifetime benchmark"], title=model,
                          color_discrete_map=COLORS, labels={"value": "RUL (min)", "variable": "Series"})
            fig.update_yaxes(range=[0, y_max])
            chart(fig, f"trajectory_{model}", height=370)
    metrics = required_table(tables, "per_bearing")
    base_scores = required_table(tables, "benchmark")
    if len(metrics):
        metrics = metrics.loc[metrics.bearing_id.eq(bearing) & metrics.seed.eq(seed)
                              & metrics.model.isin(model.lower() for model in models)]
        if len(base_scores):
            metrics = pd.concat([metrics, base_scores.loc[base_scores.scope.eq("bearing")
                                                           & base_scores.bearing_id.eq(bearing)]], ignore_index=True)
        results_table(metrics, ["model", "window_count", "mae_minutes", "rmse_minutes", "prediction_bias_minutes"])
    errors = view[["Elapsed time (min)"]].assign(**{model: view[model] - view["Actual RUL"] for model in models})
    fig = px.line(errors, x="Elapsed time (min)", y=list(models), color_discrete_map=COLORS,
                  labels={"value": "Predicted minus actual (min)", "variable": "Model"})
    fig.add_hline(y=0, line_dash="dot")
    chart(fig, "prediction_residuals", height=290)
    with st.expander("Timestamp-aligned predictions and errors"):
        detail = view[["Elapsed time (min)", *selected_columns]].copy()
        for model in models:
            detail[f"{model} signed error (min)"] = errors[model]
        st.dataframe(detail.round(4), hide_index=True, width="stretch")
        st.download_button("Download this comparison", data=detail.to_csv(index=False),
                           file_name="bearing_comparison.csv", mime="text/csv")


def reliability(tables, *, embedded=False):
    if not embedded:
        st.title("Error and reliability")
    bearing = required_table(tables, "per_bearing")
    stability = tables.get("seed_stability", pd.DataFrame())
    if len(stability):
        st.subheader("Lowest and highest three-seed MAE")
        scores = stability.loc[stability.scope.eq("bearing")].sort_values("mean_mae_minutes")
        extremes = scores.groupby("model", as_index=False).head(1).assign(Result="Lowest MAE")
        extremes = pd.concat([extremes, scores.groupby("model", as_index=False).tail(1).assign(Result="Highest MAE")])
        results_table(extremes, ["Result", "model", "bearing_id", "mean_mae_minutes", "mean_rmse_minutes", "sd_mae_minutes"])
    if len(bearing):
        st.subheader("XJTU-SY:Bearing3_3")
        case = bearing.loc[bearing.bearing_id.eq("XJTU-SY:Bearing3_3")]
        if len(case):
            results_table(case, ["model", "seed", "recorded_lifetime_minutes", "mae_minutes",
                                 "rmse_minutes", "prediction_bias_minutes"])
            st.caption("This case stays in every official aggregate. Positive signed bias indicates overprediction.")
        means = bearing.groupby(["model", "bearing_id", "dataset_source"], as_index=False)[
            ["mae_minutes", "rmse_minutes", "prediction_bias_minutes"]
        ].mean()
        paired_metric_chart(means, category="Bearing", metric="mae_minutes", key="reliability_bearings")
        with st.expander("Per-bearing MAE, RMSE and signed bias"):
            results_table(means, ["bearing_id", "dataset_source", "model", "mae_minutes", "rmse_minutes",
                                  "prediction_bias_minutes"])
        if len(stability):
            with st.expander("Per-bearing seed variability"):
                results_table(scores, ["bearing_id", "model", "seed_count", "mean_mae_minutes", "sd_mae_minutes",
                                       "mean_rmse_minutes", "sd_rmse_minutes"])
    bias = required_table(tables, "bias")
    if len(bias):
        st.subheader("Underprediction and overprediction")
        results_table(bias.loc[bias.seed.isna() & bias.scope.isin(("all", "dataset", "long_lived"))],
                      ["scope", "dataset_source", "model", "eligible_bearings", "macro_bias_minutes",
                       "macro_underprediction_fraction", "macro_overprediction_fraction"],
                      column_config={"macro_underprediction_fraction": "Underprediction fraction",
                                     "macro_overprediction_fraction": "Overprediction fraction"})
        st.caption("Fractions range from 0 to 1. Long-lived histories have a recorded lifetime above 500 minutes.")
    pred = tables.get("neural_timeseries", pd.DataFrame())
    if len(pred):
        source = st.selectbox("Error distribution dataset", ("All sources", *sorted(pred.dataset_source.unique())),
                              key="reliability_distribution")
        rows = pred if source == "All sources" else pred.loc[pred.dataset_source.eq(source)]
        curves = []
        for model, group in rows.groupby("model"):
            residual = group.predicted_rul_minutes - group.rul_minutes
            weights = 1 / group.groupby(["bearing_id", "seed"]).rul_minutes.transform("size")
            order = np.argsort(residual.to_numpy())
            curves.append(pd.DataFrame({"Signed error (min)": residual.to_numpy()[order],
                                        "Cumulative fraction": np.cumsum(weights.to_numpy()[order]) / weights.sum(),
                                        "Model": MODEL_NAMES[model]}))
        fig = px.line(pd.concat(curves, ignore_index=True), x="Signed error (min)", y="Cumulative fraction",
                      color="Model", color_discrete_map=COLORS, title="Outer-test error distribution")
        fig.add_vline(x=0, line_dash="dot")
        chart(fig, "error_distribution")
        st.caption("Each bearing–seed trajectory contributes the same total weight.")
    ranges = required_table(tables, "ranges")
    if len(ranges):
        st.subheader("Error by actual RUL range")
        chosen = ranges.loc[ranges.seed.isna() & ranges.scope.eq("all")]
        paired_metric_chart(chosen, category="range_label", metric="macro_mae_minutes", key="range_error")
        results_table(chosen, ["range_label", "model", "eligible_bearings", "unique_observations",
                               "macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes"])
        st.caption("The three late-life ranges overlap. These are post-inference evaluation categories.")
    training = table_file(PHASE8 / "VALIDATION_SUMMARY.csv", optional=True,
                          required=("model", "validation_macro_mae_minutes", "validation_macro_rmse_minutes"))
    official = tables.get("overall", pd.DataFrame())
    if not embedded and len(training) and len(official):
        st.subheader("Validation versus outer test")
        paired = training.merge(official.loc[official.seed_scope.eq("three_seed_mean")], on="model")
        results_table(paired, ["model", "validation_macro_mae_minutes", "macro_mae_minutes",
                               "validation_macro_rmse_minutes", "macro_rmse_minutes"],
                      column_config={
                          "validation_macro_mae_minutes": "Validation MAE (min)",
                          "Bearing-macro MAE (min)": "Outer-test MAE (min)",
                          "validation_macro_rmse_minutes": "Validation RMSE (min)",
                          "Mean bearing RMSE (min)": "Outer-test RMSE (min)",
                      })
        st.caption("Validation assignments support checkpoint selection and can repeat a bearing across folds. "
                   "Outer-test means weight the 21 reserved bearings equally.")


def maintenance_view(tables):
    st.title("Maintenance decision support")
    st.info("Hypothetical retrospective replay. Policy settings are illustrative. "
            "The outputs do not establish industrial savings or reliable warning performance.")
    pred = required_table(tables, "neural_timeseries")
    if pred.empty:
        return
    controls = st.columns(3)
    model = controls[0].selectbox("Model", sorted(pred.model.unique()), format_func=MODEL_NAMES.get, key="replay_model")
    seed = controls[1].selectbox("Seed", sorted(pred.seed.unique()), key="replay_seed")
    source = controls[2].selectbox("Dataset source", ("All sources", *sorted(pred.dataset_source.unique())), key="replay_source")
    sample = pred.loc[pred.model.eq(model) & pred.seed.eq(seed)]
    if source != "All sources":
        sample = sample.loc[sample.dataset_source.eq(source)]
    if sample.empty:
        st.info("The selected replay cohort has no saved predictions.")
        return
    meta = document(LIFE_HISTORY / "replay_manifest.json", optional=True)
    defaults = ReplayPolicy(**meta.get("policy", {}))
    costs = {item["name"]: CostScenario(**item) for item in meta.get("cost_scenarios", [])} or {"base": CostScenario()}
    start = float(sample.elapsed_seconds.min() / 60)
    a, b, c, d = st.columns(4)
    age = a.number_input("Scheduled age (min)", min_value=start, value=float(max(start, defaults.scheduled_age_minutes)))
    threshold = b.number_input("RUL warning threshold (min)", min_value=0.0, value=float(defaults.rul_warning_minutes))
    lead = c.number_input("Required lead (min)", min_value=0.0, value=float(defaults.required_lead_minutes))
    consecutive = d.number_input("Consecutive inspections", min_value=1, value=int(defaults.consecutive_inspections))
    scenario = st.selectbox("Cost scenario", list(costs), index=list(costs).index("base") if "base" in costs else 0)
    cost = costs[scenario]
    with st.expander("Policy and cost assumptions"):
        st.write(f"Replay starts at the first saved evaluation inspection ({start:g} min elapsed) and checks once "
                 "per minute. Each policy acts once. Observed endpoints are used retrospectively to score lead time.")
        st.dataframe(pd.DataFrame([asdict(cost)]), hide_index=True, width="stretch")
    endpoints = sample.assign(endpoint=sample.elapsed_seconds / 60 + sample.rul_minutes).groupby("bearing_id").endpoint
    if (endpoints.max() - endpoints.min()).gt(1e-8).any():
        st.error("Saved observations do not agree on the retrospective endpoint.")
        return
    policy = ReplayPolicy(age, threshold, lead, int(consecutive), 1.0)
    try:
        inputs = sample[["bearing_id", "condition", "predicted_rul_minutes"]].assign(step=sample.elapsed_seconds / 60)
        events, totals = replay_strategies(inputs, policy, (cost,), recorded_endpoints=endpoints.max().to_dict())
    except ValueError as exc:
        st.error(f"Replay is unavailable. {exc}")
        return
    names = {"run_to_failure": "Run to failure", "scheduled": "Scheduled", "rul_based": "RUL-triggered"}
    for frame in (events, totals):
        frame["Strategy"] = frame.strategy.map(names)
    chart(px.bar(totals, x="Strategy", y="total_simulated_cost_units",
                 labels={"total_simulated_cost_units": "Total simulated cost (units)"},
                 color="Strategy", color_discrete_sequence=["#626C78", "#21618C", "#478175"]), "maintenance_cost")
    results_table(totals, ["Strategy", "bearings", "preventive_replacements", "failures_before_intervention",
                           "early_replacements", "late_interventions", "mean_useful_lead_minutes",
                           "total_simulated_cost_units"])
    with st.expander("Bearing-level decisions"):
        results_table(events, ["bearing_id", "Strategy", "observed_life_minutes", "decision_age_minutes",
                               "lead_minutes", "late_intervention", "early_replacement", "simulated_cost_units"])
    st.caption("Underestimation can trigger early replacement. Overestimation can delay a trigger and reduce available lead time.")


def demonstration(tables, summary):
    st.title("Technical live demonstration")
    st.write("Run a real forward pass on an outer-test observation and compare it with its saved Phase 9 prediction.")
    predictions = required_table(tables, "neural_timeseries")
    if predictions.empty:
        return
    bearing_rows = frame_picker(predictions, "demo")
    bearing = bearing_rows.bearing_id.iloc[0]
    cols = st.columns(2)
    model = cols[0].selectbox("Model", sorted(bearing_rows.model.unique()), format_func=MODEL_NAMES.get, key="demo_model")
    seed = cols[1].selectbox("Seed", sorted(bearing_rows.seed.unique()), key="demo_seed")
    choices = bearing_rows.loc[bearing_rows.model.eq(model) & bearing_rows.seed.eq(seed)]
    if choices.empty:
        st.warning("No saved evaluation observation is available for this model and seed.")
        return
    selected = observed_time(choices, f"demo_time_{bearing}_{model}_{seed}")
    index = table_file(PHASE8 / "CHECKPOINT_INDEX.csv",
                       required=("fold", "model", "seed", "checkpoint", "checkpoint_sha256", "scalers",
                                 "scalers_sha256", "outer_bearing_reserved"))
    plan = document(PHASE8 / "RUN_CONFIG.json").get("plan", {})
    if index.empty or not {"models", "folds"} <= set(plan):
        return
    entry = index.loc[index.fold.eq(selected.fold) & index.model.eq(model) & index.seed.eq(seed)]
    if len(entry) != 1 or entry.iloc[0].outer_bearing_reserved != bearing or (
        entry.iloc[0].checkpoint_sha256 != selected.checkpoint_sha256
    ):
        st.error("The saved prediction cannot be matched to the selected outer checkpoint.")
        return
    entry = entry.iloc[0].to_dict()
    cfg = plan["models"][model]
    length = cfg["sequence_length"]
    a, b, c = st.columns(3)
    a.metric("Outer fold", selected.fold)
    b.metric("Sequence length", length)
    c.metric("Expected input shape", f"1 × {length} × {len(FEATURE_NAMES)}")
    st.code(entry["checkpoint"], language=None)
    st.caption(f"{MODEL_NAMES[model]} · {cfg['num_layers']} recurrent layer · hidden size {cfg['hidden_size']} · "
               f"{cfg['output_activation']} output · learning rate {cfg['learning_rate']:g} · "
               f"Smooth L1 β {cfg['beta']:g}")
    frame, meta = feature_frame()
    if frame.empty:
        return
    if meta["matrix_sha256"] != plan["dataset_sha256"] or (
        summary and meta["matrix_sha256"] != summary["dataset_sha256"]
    ):
        st.error("The feature matrix differs from the frozen evaluation dataset.")
        return
    row = frame.loc[frame.bearing_id.eq(bearing) & frame.elapsed_seconds.eq(selected.elapsed_seconds)]
    if len(row) != 1:
        st.warning("The saved feature observation is missing or duplicated.")
        return
    with st.expander("Inspect the 48 stored features at the selected observation"):
        st.dataframe(pd.DataFrame({"Feature": FEATURE_NAMES, "Stored value": row.iloc[0].loc[
            list(FEATURE_NAMES)
        ].to_numpy(float)}), width="stretch", hide_index=True)
    if st.button("Run live inference", type="primary", key="run_live_inference"):
        try:
            files = [within(PHASE8, entry[key]) for key in ("checkpoint", "scalers")]
            checkpoint = _checkpoint(PHASE8, entry, plan, tuple(file_version(path) for path in files))
            result = live_forward(checkpoint, frame, bearing, selected.elapsed_seconds, selected.predicted_rul_minutes)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            st.error(f"Live inference is unavailable. {exc}")
            return
        columns = st.columns(4)
        columns[0].metric("Live predicted RUL (min)", f"{result['minutes']:,.4f}")
        columns[1].metric("Saved predicted RUL (min)", f"{selected.predicted_rul_minutes:,.4f}")
        columns[2].metric("Live minus saved (min)", f"{result['delta']:+.3g}")
        columns[3].metric("Actual input shape", " × ".join(str(dim) for dim in result["tensor"].shape))
        verdict = st.success if result["matches"] else st.error
        verdict(("Live prediction matches the saved evaluation result." if result["matches"] else
                 "Live prediction falls outside the saved replay tolerance.")
                + f" Absolute tolerance {DEMO_ATOL:g} min, relative tolerance {DEMO_RTOL:g}.")
        first = result["history"].elapsed_seconds.iloc[0]
        st.caption(f"Scaled output {result['scaled_prediction']:.8g} × saved target scale "
                   f"{result['target_scale']:.8g} min. Sequence spans {first / 60:g}–"
                   f"{selected.elapsed_seconds / 60:g} min. Live and saved predictions: {result['minutes']:.8f} "
                   f"and {selected.predicted_rul_minutes:.8f} min. Recorded RUL: {selected.rul_minutes:.3f} min.")
        with st.expander("Inspect the exact standardized model tensor"):
            tensor = pd.DataFrame(result["tensor"][0].numpy(), columns=FEATURE_NAMES)
            tensor.insert(0, "Elapsed time (min)", result["history"].elapsed_seconds.to_numpy() / 60)
            st.dataframe(tensor, hide_index=True, width="stretch")
        with st.expander("Inspect the training-only scalers"):
            _, identity, mean, scale, _ = checkpoint
            st.dataframe(pd.DataFrame({"Feature": FEATURE_NAMES, "Training mean": mean, "Training scale": scale}),
                         hide_index=True, width="stretch")
            st.write(", ".join(identity["training_bearings"]))
    st.markdown("The causal sequence ends at this observation. Each vibration feature is standardized using the "
                "saved fold mean and scale. LSTM uses a gated cell state and GRU uses update and reset gates. "
                "The output layer uses the final hidden state to estimate scaled RUL. The saved target scale "
                "converts it to minutes. The endpoint supplies the displayed label for comparison.")
    with st.expander("Implementation and parameter choices"):
        st.write("The presets came from the validation experiments in Phases 6 and 7. Both use a single recurrent "
                 "layer and a Softplus head for nonnegative RUL. The selected checkpoint minimizes fold-local "
                 "bearing-macro validation MAE. Tensor axes are batch, elapsed observations and ordered features. "
                 "The RUL label is the original terminal observation time minus elapsed time, expressed in minutes.")
        st.code("src/bearing_rul/features/fixed_features.py\nsrc/bearing_rul/models/lstm.py\n"
                "src/bearing_rul/models/gru.py\ndashboard/artifact_io.py", language=None)


def limitations():
    st.title("Scientific limitations")
    st.markdown(
        "- **Small cohort.** The evaluation uses 21 physical run-to-failure histories. Overlapping windows and "
        "repeated seeds share the same bearings.\n"
        "- **Laboratory conditions.** Accelerated failure experiments cover a limited set of rigs, loads and speeds.\n"
        "- **Measurement harmonization.** A shorter XJTU-SY vibration interval and a one-minute PRONOSTIA grid "
        "change measurement support. Recorded endpoints differ from unobserved threshold-crossing times.\n"
        "- **RUL-dependent error.** Both networks substantially underestimate high RUL and overestimate close to "
        "the recorded endpoint. MAE and RMSE do not establish maintenance warning reliability.\n"
        "- **Seed variability.** The three seeds measure fit variability on the same cohort.\n"
        "- **Development-informed evaluation.** Outer bearings were excluded in their own folds. Earlier pilot "
        "work informed the global protocol on overlapping bearings. Independent external validation is pending.\n"
        "- **Deployment evidence.** The results do not demonstrate industrial deployment readiness or "
        "validated maintenance savings."
    )


def historical_view():
    st.title("Historical XJTU-SY baseline")
    st.caption("Original full-observation XJTU-SY results from the earlier five-fold protocol.")
    checkpoint_dir = HISTORICAL / "checkpoints"
    checkpoint_version = tuple((path.name, file_version(path)) for path in sorted(checkpoint_dir.glob("*.pt")))
    state = _historical(HISTORICAL, (directory_version(HISTORICAL), checkpoint_version))
    if state["complete"]:
        st.success(f"Historical artifacts are complete · all {state['verified_count']} checkpoints verified.")
    else:
        st.warning("The historical artifacts are incomplete.")
        if state["errors"]:
            st.caption(" · ".join(state["errors"]))
        if state["invalid"]:
            st.dataframe(pd.DataFrame(state["invalid"]), hide_index=True, width="stretch")
    results, trajectories, training, maintenance, features = st.tabs(
        ["Results", "Predictions", "Training", "Maintenance", "Original features"],
    )
    with results:
        if len(state["model_summary"]):
            st.dataframe(shown(state["model_summary"]).round(3), width="stretch", hide_index=True)
        if len(state["seed_metrics"]):
            paired_metric_chart(state["seed_metrics"].assign(seed=lambda frame: frame.seed.astype(str)),
                                category="Seed", metric="macro_mae_minutes", key="historical_seed_mae")
        if len(state["fold_metrics"]):
            means = state["fold_metrics"].groupby(["fold", "model"], as_index=False).macro_mae_minutes.mean()
            paired_metric_chart(means, category="fold", metric="macro_mae_minutes", key="historical_fold_mae")
    with trajectories:
        old = table_file(HISTORICAL / "predictions_common_range.csv", required=(
            "model", "seed", "bearing_id", "step", "rul_minutes", "predicted_rul_minutes",
        ))
        if len(old):
            model = st.selectbox("Historical model", sorted(old.model.unique()), format_func=MODEL_NAMES.get)
            seed = st.selectbox("Historical seed", sorted(old.seed.unique()))
            bearing = st.selectbox("Historical bearing", sorted(old.bearing_id.unique()))
            rows = old.loc[old.model.eq(model) & old.seed.eq(seed) & old.bearing_id.eq(bearing)].rename(
                columns={"rul_minutes": "Actual RUL", "predicted_rul_minutes": MODEL_NAMES[model], "step": "Elapsed time (min)"},
            )
            chart(px.line(rows, x="Elapsed time (min)", y=["Actual RUL", MODEL_NAMES[model]],
                          color_discrete_map=COLORS, labels={"value": "RUL (min)"}), "historical_trajectory")
    with training:
        if len(state["runs"]):
            st.dataframe(shown(state["runs"]).round(3), width="stretch", hide_index=True)
        if len(state["learning_curves"]):
            fold = st.selectbox("Historical fold", sorted(state["learning_curves"].fold.unique()))
            rows = state["learning_curves"].loc[state["learning_curves"].fold.eq(fold)]
            chart(px.line(shown(rows), x="epoch", y="val_macro_mae_minutes", color="Model", line_dash="Seed",
                          color_discrete_map=COLORS, labels={"val_macro_mae_minutes": "Validation MAE (min)"}),
                  "historical_learning_curve")
    with maintenance:
        replay = table_file(LIFE_HISTORY / "strategy_summary.csv", required=("cost_scenario",))
        if len(replay):
            selected = st.selectbox("Historical cost scenario", sorted(replay.cost_scenario.unique()))
            st.dataframe(replay.loc[replay.cost_scenario.eq(selected)].round(3), width="stretch", hide_index=True)
            st.caption("These are the saved historical replay scenarios, expressed in assumed cost units.")
    with features:
        original = table_file(ROOT / "data/processed/xjtu_fixed_features_48.csv",
                              required=("bearing_id", "step", *FEATURE_NAMES))
        if len(original):
            bearing = st.selectbox("Original feature bearing", sorted(original.bearing_id.unique()))
            feature = st.selectbox("Original feature", FEATURE_NAMES)
            chart(px.line(original.loc[original.bearing_id.eq(bearing)], x="step", y=feature,
                          labels={"step": "Elapsed time (min)"}), "historical_feature")
