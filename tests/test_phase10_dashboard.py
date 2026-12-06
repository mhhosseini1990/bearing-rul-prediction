"""Verify dashboard behavior with the frozen local artifacts when available."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from bearing_rul.features.fixed_features import FEATURE_NAMES
from dashboard.artifact_io import comparison_rows, live_forward, read_checkpoint, read_evaluation, read_features

ROOT = Path(__file__).resolve().parents[1]
PHASE8 = ROOT / "outputs/phase_8"
PHASE9 = ROOT / "outputs/phase_9"
FEATURES = ROOT / "data/processed/phase_1_4"


@pytest.fixture(scope="module")
def saved():
    if not (PHASE9 / "DASHBOARD_DATA_CONTRACT.json").is_file():
        pytest.skip("Final evaluation artifacts are local")
    tables, summary, errors = read_evaluation(PHASE9)
    assert not errors
    return tables, summary


def app_on(page=None):
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    if page:
        app.radio(key="research_page").set_value(page).run()
    assert not app.exception
    return app


def historical_component(function, *, evaluation=False):
    source = "from dashboard import research_views as views\n"
    if evaluation:
        source += "from dashboard.artifact_io import read_evaluation\n"
        source += f"tables, summary, errors = read_evaluation(views.ROOT / 'outputs/phase_9')\n"
    args = {"demonstration": "tables, summary", "maintenance_view": "tables"}.get(function, "")
    return AppTest.from_string(source + f"views.{function}({args})\n", default_timeout=60).run()


def test_missing_artifacts_leave_navigation_and_explain_unavailable_views(monkeypatch, tmp_path):
    monkeypatch.setenv("BEARING_RUL_PHASE9_DIR", str(tmp_path))
    app = app_on()
    assert app.radio(key="research_page").value == "RUL Predictor"
    app.radio(key="research_page").set_value("Research & Results").run()
    assert not app.exception
    assert any("verified Phase 9 comparison is unavailable" in item.value for item in app.warning)


def test_contract_and_aligned_metrics_reproduce_from_saved_predictions(saved):
    tables, summary = saved
    neural = tables["neural_timeseries"]
    assert len(neural) == summary["neural_predictions"] == 59_190
    assert not neural.duplicated(["fold", "model", "seed", "bearing_id", "elapsed_seconds"]).any()
    assert neural.bearing_id.nunique() == 21
    residual = neural.predicted_rul_minutes - neural.rul_minutes
    raw = neural.assign(absolute=residual.abs(), squared=residual**2)
    groups = raw.groupby(["model", "seed", "bearing_id"])[["absolute", "squared"]].mean()
    recomputed = groups.squared.pow(.5).groupby("model").mean()
    mae = groups.absolute.groupby("model").mean()
    official = tables["overall"].loc[tables["overall"].seed_scope.eq("three_seed_mean")].set_index("model")
    np.testing.assert_allclose(official.macro_mae_minutes, mae.reindex(official.index))
    np.testing.assert_allclose(official.macro_rmse_minutes, recomputed.reindex(official.index))
    for (bearing, seed), rows in neural.groupby(["bearing_id", "seed"]):
        matched = comparison_rows(neural, tables["benchmark_timeseries"], bearing, seed)
        assert len(matched) * 2 == len(rows)


def test_all_pages_and_metric_chart_use_verified_values(saved):
    tables, _ = saved
    app = app_on()
    assert app.radio(key="research_page").options == ["RUL Predictor", "Research & Results"]
    assert app.radio(key="research_page").value == "RUL Predictor"
    assert app.title[0].value == "Bearing RUL Predictor"
    assert len(app.get("file_uploader")) == 1
    assert app.button(key="predict_rul").disabled
    app.radio(key="research_page").set_value("Research & Results").run()
    assert app.title[0].value == "Research & Results"
    assert not app.exception and not app.error
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Verified checkpoints"] == "126"
    assert metrics["Retained observations"] == "10,474"
    assert metrics["Integrated eligible bearings"] == "21"
    assert not app.get("file_uploader")
    matrix = next(item.value for item in app.dataframe if "LSTM MAE (min)" in item.value)
    np.testing.assert_array_equal(matrix.Cohort, ["All 21 bearings", "XJTU-SY", "PRONOSTIA"])
    np.testing.assert_allclose(matrix.drop(columns="Cohort").to_numpy(), [
        [347.37, 405.42, 413.44, 460.69, 543.72, 599.15],
        [400.47, 469.83, 447.57, 501.43, 544.96, 612.34],
        [214.62, 244.38, 328.11, 358.82, 540.62, 566.17],
    ])
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    official = tables["overall"].loc[tables["overall"].seed_scope.eq("three_seed_mean")].set_index(
        "model", verify_integrity=True,
    )
    for name in ("LSTM", "GRU"):
        traces = [trace for trace in spec["data"] if trace["name"] == name]
        assert len(traces) == 2
        row = official.loc[name.lower()]
        for trace, expected in zip(traces, [row.macro_mae_minutes, row.macro_rmse_minutes]):
            points = trace["y"]
            if isinstance(points, dict):
                points = np.frombuffer(base64.b64decode(points["bdata"]), dtype=points["dtype"])
            np.testing.assert_allclose(points[trace["x"].index("All 21 bearings")], expected)


def test_dataset_and_bearing_filters_preserve_the_relevant_population(saved):
    tables, _ = saved
    app = historical_component("dataset_explorer")
    app.selectbox(key="dataset_source").set_value("XJTU-SY").run()
    app.selectbox(key="dataset_condition_XJTU-SY").set_value("40Hz10kN").run()
    picker = app.selectbox(key="dataset_bearing_XJTU-SY_40Hz10kN")
    assert "XJTU-SY:Bearing3_3" in picker.options
    assert "XJTU-SY:Bearing1_1" not in picker.options
    picker.set_value("XJTU-SY:Bearing3_3").run()
    assert {item.label: item.value for item in app.metric}["Recorded lifetime"] == "370.00 min"
    app = app_on("Research & Results")
    app.selectbox(key="prediction_source").set_value("XJTU-SY").run()
    app.selectbox(key="prediction_bearing_XJTU-SY_all").set_value("XJTU-SY:Bearing3_3").run()
    app.selectbox(key="prediction_seed").set_value(2026).run()
    chart_count = len(app.get("plotly_chart"))
    app.selectbox(key="prediction_model").set_value("GRU").run()
    assert len(app.get("plotly_chart")) == chart_count - 1
    saved_row = tables["per_bearing"].query("bearing_id == 'XJTU-SY:Bearing3_3' and model == 'gru' and seed == 2026").iloc[0]
    shown_rows = next(item.value for item in app.dataframe if "Scoring observations" not in item.value
                      and {"Model", "MAE (min)", "window_count"} <= set(item.value))
    assert shown_rows.loc[shown_rows.Model.eq("GRU"), "MAE (min)"].iloc[0] == round(saved_row.mae_minutes, 3)
    assert not app.exception


@pytest.mark.parametrize(("model", "seed", "bearing", "length"), (
    ("gru", 42, "PRONOSTIA:Bearing1_1", 10),
    ("lstm", 123, "XJTU-SY:Bearing3_3", 20),
))
def test_causal_forward_pass_reproduces_saved_predictions(saved, model, seed, bearing, length):
    tables, _ = saved
    frame, _ = read_features(FEATURES)
    plan = json.loads((PHASE8 / "RUN_CONFIG.json").read_text(encoding="utf-8"))["plan"]
    index = pd.read_csv(PHASE8 / "CHECKPOINT_INDEX.csv")
    entry = index.loc[index.outer_bearing_reserved.eq(bearing) & index.model.eq(model) & index.seed.eq(seed)].iloc[0].to_dict()
    predictions = tables["neural_timeseries"]
    sample = predictions.loc[predictions.bearing_id.eq(bearing) & predictions.model.eq(model)
                             & predictions.seed.eq(seed)].iloc[8]
    checkpoint = read_checkpoint(PHASE8, entry, plan)
    outcome = live_forward(checkpoint, frame, bearing, sample.elapsed_seconds, sample.predicted_rul_minutes)
    assert outcome["matches"] and tuple(outcome["tensor"].shape) == (1, length, 48)
    altered = frame.loc[frame.bearing_id.eq(bearing)].copy()
    altered["rul_minutes"] = -999
    altered.loc[altered.elapsed_seconds.gt(sample.elapsed_seconds), list(FEATURE_NAMES)] = -999
    replay = live_forward(checkpoint, altered, bearing, sample.elapsed_seconds, sample.predicted_rul_minutes)
    np.testing.assert_array_equal(outcome["tensor"].numpy(), replay["tensor"].numpy())
    assert outcome["minutes"] == replay["minutes"]


def test_live_demo_buttons_run_checkpoint_inference(saved):
    app = historical_component("demonstration", evaluation=True)
    app.button(key="run_live_inference").click().run()
    assert not app.exception
    assert any("matches the saved evaluation result" in item.value for item in app.success)
    assert {m.label: m.value for m in app.metric}["Actual input shape"] == "1 × 10 × 48"
    app.selectbox(key="demo_source").set_value("XJTU-SY").run()
    app.selectbox(key="demo_bearing_XJTU-SY_all").set_value("XJTU-SY:Bearing3_3").run()
    app.selectbox(key="demo_model").set_value("lstm").run()
    app.selectbox(key="demo_seed").set_value(123).run()
    app.button(key="run_live_inference").click().run()
    assert not app.exception
    assert any("matches the saved evaluation result" in item.value for item in app.success)
    assert {m.label: m.value for m in app.metric}["Actual input shape"] == "1 × 20 × 48"


def test_fractional_pronostia_label_is_preserved_in_explorer(saved):
    app = historical_component("feature_explorer")
    app.selectbox(key="label_bearing_PRONOSTIA_all").set_value("PRONOSTIA:Bearing2_1").run()
    picker = app.selectbox(key="label_time_PRONOSTIA:Bearing2_1")
    picker.set_value(151 * 60).run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Current elapsed time"] == "151.000 min"
    assert metrics["Stored RUL"] == "0.667 min"
    assert not app.exception


def test_replay_threshold_changes_only_the_displayed_hypothetical_cohort(saved):
    app = historical_component("maintenance_view", evaluation=True)
    app.selectbox(key="replay_source").set_value("PRONOSTIA").run()
    threshold = next(widget for widget in app.number_input if widget.label == "RUL warning threshold (min)")
    threshold.set_value(0.0).run()
    totals = next(item.value for item in app.dataframe if "total_simulated_cost_units" in item.value)
    assert set(totals.Strategy) == {"Run to failure", "Scheduled", "RUL-triggered"}
    assert totals.bearings.eq(6).all()
    assert totals.loc[totals.Strategy.eq("RUL-triggered"), "failures_before_intervention"].iat[0] == 6
    assert not app.error
