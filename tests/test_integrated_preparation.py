import hashlib
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
import pytest
import torch

from bearing_rul.data.integrated import (
    COLUMNS, History, acquisition_timeline, extract_history, load_pronostia_snapshot, minute_labels,
    validate_matrix,
)
from bearing_rul.data.lobo import build_lobo, verify_lobo
from bearing_rul.data.lobo_preprocessing import (
    fit_feature_scaler, fit_target_scale, fold_rows, inverse_target, make_windows,
)
from bearing_rul.data.window_sampling import bearing_sampler
from bearing_rul.features.fixed_features import FEATURE_GROUPS, FEATURE_NAMES, FEATURE_SET_SHA256
from bearing_rul.models.gru import GRURegressor
from bearing_rul.models.lstm import LSTMRegressor


def matrix():
    rows = []
    for bearing in range(8):
        source = "XJTU-SY" if bearing < 4 else "PRONOSTIA"
        count = 31 + bearing
        last = (count - 1) * 60 + (20 if source == "PRONOSTIA" else 0)
        for i in range(count):
            elapsed = i * 60
            step = i if source == "XJTU-SY" else i * 6
            rows.append((f"{source}:{bearing}", source, str(bearing), str(bearing % 2), 1800, 4000,
                         step, elapsed, np.nan if source == "XJTU-SY" else 30_000 + elapsed,
                         "fixture", last, (last - elapsed) / 60, str(step),
                         *(bearing * 100 + i + np.arange(48, dtype=float))))
    return pd.DataFrame(rows, columns=COLUMNS)


def folds_for(frame):
    columns = ["bearing_id", "dataset_source", "condition"]
    return build_lobo(frame[columns].drop_duplicates())


def test_registry_and_feature_implementation_are_preserved():
    assert tuple(map(len, FEATURE_GROUPS.values())) == (8, 16, 16, 8)
    assert tuple(COLUMNS[-48:]) == FEATURE_NAMES
    assert FEATURE_SET_SHA256 == "18692d899aafd55be58a5a01fd66892c2b7f8cb8e1bdad75d2f09a34deaf2b0f"
    source = Path(__file__).resolve().parents[1] / "src/bearing_rul/features/fixed_features.py"
    canonical = source.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(canonical).hexdigest() == "672f294f0db787bd5a588a4563363c95eb5f5f9bb5068632cfc9e3ed38b5cd3e"
    validate_matrix(matrix())


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_features_fail(value):
    frame = matrix()
    frame.loc[0, FEATURE_NAMES[0]] = value
    with pytest.raises(ValueError, match="Missing or non-finite"):
        validate_matrix(frame)


def test_order_duplicate_and_rul_errors_fail():
    frame = matrix()
    with pytest.raises(ValueError, match="columns and order"):
        validate_matrix(frame.loc[:, list(reversed(COLUMNS))])
    with pytest.raises(ValueError, match="Duplicate observation"):
        validate_matrix(pd.concat([frame, frame.iloc[:1]]))
    with pytest.raises(ValueError, match="chronological"):
        validate_matrix(frame.iloc[::-1])
    damaged = frame.copy()
    damaged.loc[0, "rul_minutes"] *= 60
    with pytest.raises(ValueError, match="minute RUL"):
        validate_matrix(damaged)


def test_pronostia_clock_and_original_unretained_endpoint():
    nominal, invalid = acquisition_timeline([86390, 0, 10, 20, 30, 40, 50, 60], 10)
    assert not invalid.any()
    np.testing.assert_array_equal(nominal, np.arange(8) * 10)
    rul = minute_labels(nominal, nominal[-1])
    assert rul[0] == pytest.approx(70 / 60)
    assert rul[-1] == 0
    assert rul[6] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="chronology"):
        minute_labels([0, 20, 10], 20)
    with pytest.raises(ValueError, match="endpoint"):
        minute_labels([0, 30], 20)
    with pytest.raises(ValueError, match="clock discontinuity"):
        acquisition_timeline([0, 10, 500, 30, 40], 10)
    _, anomalies = acquisition_timeline([0, 10, 500, 30, 40], 10, verified_files=True)
    assert np.flatnonzero(anomalies).tolist() == [2]
    with pytest.raises(ValueError, match="clock discontinuity"):
        acquisition_timeline([0, 10, 20, 40, 50], 10, verified_files=True)


def test_pronostia_raw_channels_and_missing_history(tmp_path):
    path = tmp_path / "acc_00001.csv"
    path.write_bytes(b"8;1;2;1.25e+05;2;-3\n" * 2560)
    signal, clock = load_pronostia_snapshot(path, crc32(path.read_bytes()))
    assert clock == 28862.125
    assert tuple(signal[0]) == (2.0, -3.0)
    with pytest.raises(ValueError, match="official learning archive"):
        load_pronostia_snapshot(path, 0)
    history = History("PRONOSTIA", "Bearing1_1", "condition_1", 1800, 4000, 10, tmp_path, 2)
    retained, native, meta = extract_history(history)
    assert retained is None and native is None and not meta["training_eligible"]
    assert "acc_00002.csv" in meta["issue"]


def test_lobo_reproducibility_and_partition_independence():
    frame = matrix()
    folds = folds_for(frame)
    assert folds == folds_for(frame.sample(frac=1, random_state=123))
    verify_lobo(folds, frame.bearing_id.unique())
    for split in folds.values():
        rows = fold_rows(frame, split)
        assert [len(set(p.bearing_id)) for p in rows.values()] == [5, 2, 1]
        assert set(rows["val"].dataset_source) == {"PRONOSTIA", "XJTU-SY"}
        assert sum(len(part) for part in rows.values()) == len(set().union(*(set(part.index) for part in rows.values())))
    invalid = {**folds["fold_01"], "val": folds["fold_01"]["test"] * 2}
    with pytest.raises(ValueError, match="overlapping"):
        fold_rows(frame, invalid)


@pytest.mark.parametrize("length", [10, 20, 30])
def test_scaling_windows_sampling_and_model_inputs(length):
    frame = matrix()
    split = folds_for(frame)["fold_01"]
    rows = fold_rows(frame, split)
    scaler = fit_feature_scaler(rows["train"])
    np.testing.assert_allclose(scaler.mean_, rows["train"].loc[:, FEATURE_NAMES].mean())
    changed = frame.copy()
    held_out = ~changed.bearing_id.isin(split["train"])
    changed.loc[held_out, list(FEATURE_NAMES)] += 5000
    changed.loc[held_out, "rul_minutes"] += 5000
    after = fold_rows(changed, split)
    other_scaler = fit_feature_scaler(after["train"])
    np.testing.assert_array_equal(scaler.mean_, other_scaler.mean_)
    np.testing.assert_array_equal(scaler.scale_, other_scaler.scale_)
    train = make_windows(rows["train"], length, scaler)
    scale = fit_target_scale(train)
    assert scale == fit_target_scale(make_windows(after["train"], length, other_scaler))
    assert scale == pytest.approx(max(np.quantile(train.rul_minutes, 0.95), 1.0))
    for name in rows:
        part = make_windows(rows[name], length, scaler)
        assert tuple(part.inputs.shape) == (len(part.trace), length, 48)
        for trace, x, target in zip(part.trace.itertuples(), part.inputs, part.rul_minutes, strict=True):
            span = rows[name].loc[rows[name].bearing_id.eq(trace.bearing_id) &
                                  rows[name].elapsed_seconds.between(trace.start_elapsed_seconds, trace.elapsed_seconds)]
            assert len(span) == length and span.dataset_source.nunique() == 1
            expected = scaler.transform(span.loc[:, FEATURE_NAMES].to_numpy())
            np.testing.assert_allclose(x, expected, atol=1e-6)
            assert trace.observation_index == span.observation_index.iloc[-1]
            assert target == span.rul_minutes.iloc[-1]
        x, y = next(iter(part.loader(scale, 128)))
        np.testing.assert_allclose(inverse_target(y[:, 0], scale), part.rul_minutes[:len(y)], rtol=2e-7)
        np.testing.assert_array_equal(next(iter(part.loader(scale, 128)))[1], y)
    high = make_windows(after["val"], length, scaler)
    assert next(iter(high.loader(scale, 128)))[1].max() > 1
    owners = train.trace.bearing_id
    sampler = bearing_sampler(owners, 42)
    weights = pd.Series(sampler.weights.numpy()).groupby(owners).sum()
    np.testing.assert_allclose(weights, np.ones(len(split["train"])))
    assert list(sampler) == list(bearing_sampler(owners, 42))
    assert set(owners.iloc[list(bearing_sampler(owners, 42))]) == set(split["train"])
    x, y = next(iter(train.loader(scale, 2, sampling_seed=42)))
    with torch.inference_mode():
        for constructor in (LSTMRegressor, GRURegressor):
            prediction = constructor(48, 32, 1, "softplus")(x)
            assert prediction.shape == y.shape and torch.isfinite(prediction).all()


def test_short_bearings_are_visible():
    frame = matrix().iloc[:8]
    windows = make_windows(frame, 10, fit_feature_scaler(frame))
    assert windows.short_bearings == ("XJTU-SY:0",)
    assert windows.inputs.shape == (0, 10, 48)
    with pytest.raises(ValueError, match="training window RUL"):
        fit_target_scale(windows)
