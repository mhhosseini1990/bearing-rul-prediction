"""The prediction workflow and the consolidated research page."""
from hashlib import sha256

import pandas as pd
import plotly.express as px
import streamlit as st

from bearing_rul.features.fixed_features import FEATURE_GROUPS, FEATURE_SET_SHA256
from dashboard import research_views as views
from dashboard.artifact_io import file_version, json_file, within
from dashboard.predictor import load_application_pair, parse_upload, predict_upload

ROOT, PHASE8, PHASE10 = views.ROOT, views.PHASE8, views.PHASE10
APP_CONFIG = ROOT / "configs/experiments/rul_prediction_application.json"
DISCLAIMER = "Research prototype. Predictions are estimates and have not been independently validated for industrial deployment."
EXAMPLES = {
    "XJTU-SY": "example_xjtu_bearing.csv",
    "PRONOSTIA": "example_pronostia_bearing.csv",
}
COHORTS = ["All 21 bearings", "XJTU-SY", "PRONOSTIA"]


@st.cache_resource(show_spinner=False)
def _models(config_path, phase8, version):
    return load_application_pair(config_path, phase8)


def _available_pair():
    entries = json_file(APP_CONFIG)["checkpoint_pairs"]["default"]
    paths = [APP_CONFIG, PHASE8 / "RUN_CONFIG.json"]
    paths.extend(within(PHASE8, entry[key]) for entry in entries.values() for key in ("checkpoint", "scalers"))
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("One or more required Phase 8 model files are missing.")
    return _models(APP_CONFIG, PHASE8, tuple(file_version(path) for path in paths))


def _download(label, path, mime="text/plain"):
    if path.is_file():
        st.download_button(label, data=path.read_bytes(), file_name=path.name, mime=mime, on_click="ignore")


def predictor_view():
    st.title("Bearing RUL Predictor")
    st.subheader("Intelligent Predictive Maintenance System")
    st.write("Upload one vibration CSV for a single bearing to estimate remaining useful life at the latest observation.")
    with st.container(border=True):
        st.markdown("**CSV format**  `elapsed_seconds,horizontal,vertical`")
        st.caption("Use at least 20 consecutive snapshots (51,200 rows for 20 snapshots), exactly 2,560 samples per "
                   "snapshot, 60 seconds between snapshots, and horizontal and vertical acceleration in g at "
                   "25,600 Hz (0.1 seconds per snapshot). Keep the original sample order.")
        st.caption("Verify the sampling frequency and units at acquisition. The CSV's values cannot establish them.")
        for column, (source, filename) in zip(st.columns(2), EXAMPLES.items()):
            with column:
                _download(f"Download {source} example", PHASE10 / "examples" / filename, "text/csv")
        file = st.file_uploader("Upload one vibration CSV", type="csv", accept_multiple_files=False)
        upload = None
        checkpoints = None
        if file is not None:
            content = file.getvalue()
            upload_hash = sha256(content).hexdigest()
            if st.session_state.get("upload_hash") != upload_hash:
                st.session_state["upload_hash"] = upload_hash
                st.session_state.pop("upload_result", None)
            try:
                upload = parse_upload(content)
            except ValueError as exc:
                st.error(str(exc))
            if upload is not None:
                st.success(f"CSV validated · {len(upload.timestamps)} snapshots · latest at {upload.timestamps[-1]:,} s")
                try:
                    checkpoints = _available_pair()
                except (OSError, ValueError, RuntimeError, KeyError) as exc:
                    st.error(f"Prediction is unavailable. {exc}")
        else:
            st.session_state.pop("upload_hash", None)
            st.session_state.pop("upload_result", None)
        if st.button("Predict Remaining Useful Life", type="primary", key="predict_rul", disabled=checkpoints is None):
            st.session_state.pop("upload_result", None)
            try:
                with st.spinner("Extracting vibration features and predicting RUL…"):
                    st.session_state["upload_result"] = predict_upload(upload, checkpoints)
            except (ValueError, RuntimeError, OverflowError) as exc:
                st.error(f"These measurements could not be processed. {exc}")
    result = st.session_state.get("upload_result")
    if result and checkpoints is not None:
        for column, (name, prediction) in zip(st.columns(2), result.items()):
            minutes = prediction["minutes"]
            hours, remainder = divmod(round(minutes), 60)
            with column:
                st.metric(f"{name.upper()} Prediction", f"{minutes:,.2f} min", f"About {hours:,} h {remainder} min",
                          delta_color="off", delta_arrow="off")
        st.caption(f"Latest observation · {upload.timestamps[-1]:,} s elapsed "
                   f"({upload.timestamps[-1] / 60:,.2f} min)")
    st.info(DISCLAIMER)


def comparison_metrics(tables):
    if not {"overall", "dataset", "benchmark"} <= tables.keys():
        return pd.DataFrame()
    overall = tables["overall"].loc[lambda f: f.seed_scope.eq("three_seed_mean")].assign(Cohort=COHORTS[0])
    by_source = tables["dataset"].loc[lambda f: f.seed_scope.eq("three_seed_mean")].assign(
        Cohort=lambda f: f.dataset_source,
    )
    benchmark = tables["benchmark"].loc[lambda f: f.scope.isin(["all", "dataset"])].assign(
        Cohort=lambda f: f.dataset_source.fillna(COHORTS[0]),
    )
    return views.shown(pd.concat([overall, by_source, benchmark], ignore_index=True))


def _comparison(tables):
    st.header("Final outer-test results")
    metrics = comparison_metrics(tables)
    if metrics.empty:
        st.warning("The verified Phase 9 comparison is unavailable.")
        return
    fields = [views.METRIC_NAMES[key] for key in ("macro_mae_minutes", "macro_rmse_minutes")]
    models = list(views.MODEL_NAMES.values())
    wide = metrics.pivot(index="Cohort", columns="Model", values=fields).reindex(COHORTS)
    summary = pd.DataFrame({
        f"{model} {measure} (min)": wide[field, model]
        for model in models for field, measure in zip(fields, ["MAE", "RMSE"])
    }).reset_index()
    st.dataframe(summary.round(2), hide_index=True, width="stretch", key="application_outer_metrics")
    chart_data = metrics.melt(id_vars=["Cohort", "Model"], value_vars=fields, var_name="Measure", value_name="Minutes")
    chart_data["Measure"] = chart_data.Measure.map(dict(zip(fields, ["MAE", "RMSE"])))
    chart = px.bar(chart_data, x="Cohort", y="Minutes", color="Model", facet_col="Measure", barmode="group",
                   color_discrete_map=views.COLORS,
                   category_orders={"Cohort": COHORTS, "Model": models, "Measure": ["MAE", "RMSE"]})
    chart.for_each_annotation(lambda item: item.update(text=item.text.split("=")[-1]))
    views.chart(chart, "application_outer_chart", height=340)
    st.caption("MAE averages absolute errors. RMSE takes the square root of the mean squared errors, giving larger "
               "misses more weight. Each metric is calculated per bearing, then averaged with equal bearing weight "
               "and across the three neural seeds. All models and the train-only age-based lifetime benchmark "
               "use identical scoring timestamps from elapsed minute 29.")
    st.caption("At each elapsed age, the benchmark averages the remaining life of training bearings whose "
               "lifetimes reach that age. It returns zero when none reach that age. The benchmark leads on both "
               "pooled error metrics, which give more influence to longer histories.")


def _dataset_features():
    st.subheader("Original and integrated datasets")
    manifest = views.table_file(views.FEATURES / "DATASET_MANIFEST.csv", required=(
        "training_eligible", "dataset_source", "bearing_id", "condition", "original_snapshot_count",
        "retained_snapshot_count", "recording_interval_seconds",
    ))
    if len(manifest):
        eligible = manifest.loc[manifest.training_eligible.eq(True)]
        counts = eligible.groupby("dataset_source").agg(
            Bearings=("bearing_id", "nunique"), Conditions=("condition", "nunique"),
            Original=("original_snapshot_count", "sum"), Retained=("retained_snapshot_count", "sum"),
            Cadence=("recording_interval_seconds", "first"),
        ).reindex(["XJTU-SY", "PRONOSTIA"])
        integrated_bearings, original, retained = counts[["Bearings", "Original", "Retained"]].sum()
        a, b = st.columns(2)
        a.metric("Integrated eligible bearings", f"{integrated_bearings:,}")
        b.metric("Retained observations", f"{retained:,}")
        xjtu = counts.loc["XJTU-SY"]
        st.write(f"The original XJTU-SY experiment used {xjtu.Bearings} bearings in {xjtu.Conditions} operating "
                 f"conditions and {xjtu.Original:,} full-length observations. The integrated cohort started "
                 f"with {original:,} original observations across both sources.")
        st.dataframe(counts.reset_index(names="Dataset").rename(
            columns={"Original": "Original observations", "Retained": "Retained observations", "Cadence": "Native interval (s)"},
        ), hide_index=True, width="stretch")
    st.write("PRONOSTIA adds complete run-to-endpoint histories from a different rig and other speed and load "
             "settings. XJTU-SY originally recorded 32,768 samples every minute (1.28 s) and PRONOSTIA recorded "
             "2,560 every 10 seconds (0.1 s). Both use horizontal and vertical acceleration in g at 25,600 Hz. "
             "The common grid uses the first 2,560 XJTU-SY samples and every sixth PRONOSTIA snapshot.")
    st.subheader("Features and recorded-life target")
    st.dataframe(pd.DataFrame({"Family": ["DWT", "WPT", "Time domain", "Frequency domain", "Total"],
                               "Features": [*(len(group) for group in FEATURE_GROUPS.values()), 48]}),
                 hide_index=True, width="stretch")
    st.write("DWT energies summarize vibration across scales. WPT band RMS resolves finer frequency bands. "
             "Time-domain descriptors capture amplitude and impulsiveness. Frequency-domain descriptors summarize "
             "the amplitude spectrum and its centroid. The wavelet transforms use db4, level 3 and symmetric extension. "
             "The project's fixed two-channel registry draws on the feature families documented in the literature "
             "review. [Dhungana et al.](https://doi.org/10.1007/s00170-025-17139-6) · "
             "[Li et al.](https://doi.org/10.3390/s23031144)")
    st.latex(r"\mathrm{RUL}_{\mathrm{minutes}} = (t_{\mathrm{recorded\ endpoint}} - t_{\mathrm{observation}}) / 60")
    st.caption(f"The label is remaining recorded lifetime in minutes, calculated from observation and endpoint "
               f"times in seconds. Predicted RUL is the model estimate from vibration history. "
               f"Feature registry SHA-256 `{FEATURE_SET_SHA256}`.")


def _methodology(summary):
    st.subheader("Bearing-disjoint experimental design")
    st.write("The original five-fold XJTU-SY experiment used 9 training, 3 validation and 3 test bearings per fold "
             "and three random seeds. Bearing-level separation keeps overlapping windows and repeated observations "
             "from the same physical run out of different partitions.")
    plan = views.document(PHASE8 / "RUN_CONFIG.json").get("plan")
    if not plan:
        return
    fold = next(iter(plan["folds"].values()))
    st.write(f"The final leave-one-bearing-out (LOBO) protocol used {len(plan['folds'])} outer folds, each with "
             f"{len(fold['train'])} training, {len(fold['val'])} validation and {len(fold['test'])} outer-test bearing. "
             f"Seeds {', '.join(map(str, plan['seeds']))} repeat each architecture. "
             "Strategy A gives each training bearing equal sampling probability.")
    if summary:
        st.metric("Verified checkpoints", f"{summary['checkpoint_count']:,}")
    st.code("Harmonized vibration → 48 features → 21 bearing-disjoint folds\n"
            "  Train (18)      → fit scalers and sample bearing-balanced windows → train\n"
            "  Validate (2)   → apply frozen scalers → select checkpoint by macro MAE\n"
            "  Outer test (1) → apply frozen scalers and checkpoint → score at matched times", language=None)
    settings = {
        "sequence_length": "Sequence length", "hidden_size": "Hidden size", "num_layers": "Recurrent layers",
        "learning_rate": "Learning rate", "batch_size": "Batch size", "optimizer": "Optimizer",
        "weight_decay": "Weight decay", "gradient_clip": "Gradient clipping", "output_activation": "Output",
        "loss": "Loss", "beta": "Smooth L1 beta", "scheduler": "Scheduler",
    }
    st.dataframe(pd.DataFrame({
        "Setting": settings.values(),
        **{model.upper(): [str(plan["models"][model].get(key)) for key in settings] for model in ("lstm", "gru")},
    }), hide_index=True, width="stretch")
    st.write("Sequence length sets the vibration history. Hidden size sets recurrent state capacity. Learning rate "
             "controls update size and batch size sets the windows per update. Smooth L1 is quadratic near zero "
             "error and linear for larger errors. Training-only feature standardization adjusts each input scale, "
             "and training-only target scaling stabilizes fitting before conversion back to minutes.")
    budget = plan["budget"]
    st.write(f"Early stopping can end training when validation error stops improving. In Phase 8 both models ran to the "
             f"fixed budget of {budget['maximum_steps']:,} optimizer steps, with bearing-macro validation MAE "
             f"checked every {budget['evaluation_steps']} steps and the earliest best checkpoint retained. "
             "The predefined seeds capture training variability on the same cohort.")


REPORTS = (
    ("Original baseline", "Five-fold full-length XJTU-SY benchmark established for both architectures.",
     "docs/phase_1_4/BASELINE_SNAPSHOT.txt"),
    ("Dataset expansion", "Added six eligible PRONOSTIA histories and a common observation representation.",
     "docs/phase_1_4/DATASET_INTEGRATION_REPORT.txt"),
    ("Bearing-disjoint LOBO splitting", "Froze 21 outer folds and the 18/2/1 bearing assignment policy.",
     "docs/phase_1_4/LOBO_SPLIT_REPORT.txt"),
    ("Data preprocessing", "Verified fold-local scaling, causal windows and the unchanged feature registry.",
     "docs/phase_1_4/PREPROCESSING_VALIDATION_REPORT.txt"),
    ("Initial training", "Ran pilots and identified persistent underprediction on the longest validation history.",
     "outputs/phase_5/PHASE_5_INITIAL_TRAINING_REPORT.txt"),
    ("Controlled hyperparameter optimization", "Retained the LSTM reference and selected a shorter GRU history, "
     "lower learning rate and smaller Smooth L1 beta.", "outputs/phase_6/PHASE_6_CONTROLLED_OPTIMIZATION_REPORT.txt"),
    ("Sampling strategy evaluation", "Compared RUL imbalance strategies and retained bearing-balanced training.",
     "outputs/phase_7/PHASE_7_TRAINING_STRATEGY_REPORT.txt"),
    ("Final training", "Verified 126 fold, architecture and seed checkpoints using validation histories.",
     "outputs/phase_8/PHASE_8_FINAL_TRAINING_REPORT.txt"),
    ("Final outer-test evaluation", "Scored all 21 held-out bearings, with LSTM recording the lowest macro errors.",
     "outputs/phase_9/PHASE_9_FINAL_EVALUATION_REPORT.txt"),
    ("Prediction application", "Connected a single raw-vibration upload to both frozen models.",
     "outputs/phase_10/PHASE_10_FINAL_APPLICATION_REPORT.txt"),
)


def _historical(tables):
    history = views.required_table(tables, "historical_comparison")
    if len(history):
        matched = history.loc[history.scope.eq("matched_xjtu") & history.seed_scope.eq("three_seed_mean")]
        views.results_table(matched, ["model", "eligible_bearings", "unique_observations",
                                     "historical_macro_mae_minutes", "current_macro_mae_minutes",
                                     "historical_macro_rmse_minutes", "current_macro_rmse_minutes",
                                     "relative_mae_improvement_percent"])
        for row in matched.sort_values("model", ascending=False).itertuples():
            shift = row.relative_mae_improvement_percent
            st.write(f"{row.model.upper()} MAE {'decreased' if shift >= 0 else 'increased'} by {abs(shift):.2f}%.")
        st.caption("The comparison matches XJTU-SY bearings, timestamps and seeds. Training cohorts, signal duration, "
                   "split protocols and optimization settings all differed, so the effect of dataset expansion "
                   "alone cannot be isolated.")
    with st.expander("Original experiment artifacts"):
        views.historical_view()


def research_view(tables, summary, errors):
    st.title("Research & Results")
    st.write("This study compares LSTM and GRU estimates of rolling-bearing remaining useful life from two-channel "
             "vibration. It uses wavelet and statistical features to study condition monitoring for potential "
             "predictive maintenance. The evidence comes from accelerated laboratory histories.")
    if errors:
        with st.expander("Local artifact status"):
            for name, message in errors.items():
                st.write(f"{name.replace('_', ' ').capitalize()} · {message}")
    _comparison(tables)
    with st.expander("Datasets, features and target"):
        _dataset_features()
    with st.expander("Experimental methodology and model settings"):
        _methodology(summary)
    with st.expander("Final validation results"):
        validation = views.table_file(PHASE8 / "VALIDATION_SUMMARY.csv", required=(
            "model", "completed_runs", "validation_macro_mae_minutes", "validation_macro_rmse_minutes",
        ))
        if len(validation):
            views.results_table(validation, ["model", "completed_runs", "validation_macro_mae_minutes",
                                             "validation_macro_rmse_minutes", "median_best_step"], column_config={
                "completed_runs": "Runs", "validation_macro_mae_minutes": "Validation MAE (min)",
                "validation_macro_rmse_minutes": "Validation RMSE (min)", "median_best_step": "Median checkpoint step",
            })
        st.caption("Fold-local validation selected checkpoints. Validation bearings can recur across folds.")
    with st.expander("Operating conditions, benchmark wins and seed variability"):
        conditions = views.required_table(tables, "condition")
        if len(conditions):
            source = st.selectbox("Dataset for condition results", sorted(conditions.dataset_source.unique()),
                                  key="condition_results_source")
            rows = conditions.loc[conditions.dataset_source.eq(source) & conditions.seed_scope.eq("three_seed_mean")]
            views.paired_metric_chart(rows, category="Condition", metric="macro_mae_minutes", key="condition_metrics")
            views.results_table(rows, ["condition", "model", "eligible_bearings", "speed_rpm", "load_n",
                                       "macro_mae_minutes", "macro_rmse_minutes", "macro_bias_minutes"])
        paired = views.required_table(tables, "benchmark_comparison")
        if len(paired):
            views.results_table(paired.loc[paired.scope.eq("all") & paired.seed_scope.eq("three_seed_mean")],
                                ["model", "eligible_bearings", "bearings_with_lower_mae", "bearings_with_lower_rmse"])
        views.seed_results(tables)
    with st.expander("Outer-test trajectories by bearing and seed"):
        views.prediction_view(tables, embedded=True)
    with st.expander("Per-bearing errors, prediction bias and endpoint performance"):
        views.reliability(tables, embedded=True)
    with st.expander("Historical XJTU-SY comparison"):
        _historical(tables)
    st.header("Scientific conclusion and limitations")
    if not comparison_metrics(tables).empty:
        st.write("LSTM achieved the lowest overall MAE and RMSE. Both neural models improved on the lifetime "
                 "benchmark on average and each recorded lower MAE on 16 of 21 bearings. GRU had lower "
                 "MAE variability across seeds. Both underestimated large RUL and tended to overestimate near the "
                 "recorded endpoint.")
    st.write("The 21 physical histories come from accelerated laboratory experiments. Rig and operating-condition "
             "differences can shift the feature distributions. Harmonization shortens the XJTU-SY signal window. "
             "The recorded endpoint has finite acquisition resolution and can differ from the physical threshold "
             "crossing. Pilot development used overlapping bearings across folds. The result is development-informed, "
             "with limited evidence about unseen environments and independent external validation still pending.")
    with st.expander("Research timeline, reports and references"):
        for number, (title, outcome, path) in enumerate(REPORTS, 1):
            st.markdown(f"**{number}. {title}** · {outcome}")
            _download(f"Download {title} report", ROOT / path)
        _download("Download feature compatibility report", ROOT / "docs/phase_1_4/FEATURE_COMPATIBILITY_REPORT.txt")
        literature = ROOT / "docs/literature"
        _download("Download feature literature references", literature / "FEATURE_REFERENCES.txt")
        _download("Download literature method comparison", literature / "LITERATURE_METHOD_COMPARISON.txt")
        _download("Download standard CSV format", PHASE10 / "STANDARD_CSV_FORMAT.txt")
        _download("Download live demo guide", PHASE10 / "LIVE_DEMO_GUIDE.txt")
        st.markdown(
            "Acquisition protocols and data provenance. [XJTU-SY dataset publisher](https://biaowang.tech/xjtu-sy-bearing-datasets/) "
            "· [IEEE PHM 2012 challenge documentation](https://raw.githubusercontent.com/wkzs111/phm-ieee-2012-data-challenge-dataset/master/IEEEPHM2012-Challenge-Details.pdf) "
            "· [NASA FEMTO archive](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)\n\n"
            "Literature covered in the project archive. "
            "[Dhungana et al., wavelet feature fusion](https://doi.org/10.1007/s00170-025-17139-6) · "
            "[Li et al., vibration features and GRU](https://doi.org/10.3390/s23031144) · "
            "[Wang et al., XJTU-SY prognostics](https://doi.org/10.1109/TR.2018.2882682) · "
            "[Han et al., maintenance context](https://doi.org/10.1016/j.ress.2021.107560)"
        )
