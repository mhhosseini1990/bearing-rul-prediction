"""Verify standardized inputs and the frozen application prediction pipeline."""
import json
from pathlib import Path

import numpy as np
import pytest

from bearing_rul.features.fixed_features import FEATURE_SET_SHA256
from dashboard.predictor import COLUMNS, SAMPLES, load_application_pair, parse_upload
from scripts.verify_rul_application import verify

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/rul_prediction_application.json"
PHASE8 = ROOT / "outputs/phase_8"


def snapshot(elapsed, samples=SAMPLES, measurement="-0.125,0.25"):
    return (f"{elapsed},{measurement}\n" * samples).encode()


def payload(*snapshots, header=",".join(COLUMNS)):
    return f"{header}\n".encode() + b"".join(snapshots)


def test_valid_upload_keeps_repeated_rows_and_latest_consecutive_history():
    upload = parse_upload(payload(*(snapshot(5 + i * 60, measurement=f"{i},-2") for i in range(23))))
    assert upload.timestamps == tuple(range(5, 5 + 23 * 60, 60))
    assert upload.signal.shape == (20, 2560, 2)
    np.testing.assert_array_equal(upload.signal[:, 0, 0], np.arange(3, 23))
    np.testing.assert_array_equal(upload.signal[:, 0], upload.signal[:, -1])


@pytest.mark.parametrize(("bad_file", "message"), [
    (payload(header="elapsed_seconds,horizontal"), "headers must be"),
    (payload(snapshot(0, measurement="none,0")), "missing or nonnumeric"),
    (payload(snapshot(0, measurement=",0")), "missing or nonnumeric"),
    (payload(snapshot(0, measurement="NaN,0")), "missing or infinite"),
    (payload(snapshot(0, measurement="0,Inf")), "missing or infinite"),
    (payload(snapshot(0, measurement="1,2,3")), "exactly three"),
    (payload(snapshot("0.5")), "whole elapsed timestamp"),
    (payload(snapshot(0, SAMPLES - 1)), "exactly 2,560 samples"),
    (payload(snapshot(0, SAMPLES + 1)), "exactly 2,560 samples"),
    (payload(snapshot(0), snapshot(120)), "exactly 60 seconds"),
    (payload(snapshot(60), snapshot(0)), "chronological order"),
    (payload(snapshot(0), snapshot(60), snapshot(0)), "grouped together"),
    (payload(*(snapshot(i * 60) for i in range(19))), "At least 20"),
    (b"\xff", "readable UTF-8"),
], ids=["headers", "text", "missing", "nan", "infinity", "extra-column", "fractional-time",
        "short", "long", "gap", "out-of-order", "repeated-group", "insufficient-history", "encoding"])
def test_validation_rejects_malformed_or_incompatible_csv(bad_file, message):
    with pytest.raises(ValueError, match=message):
        parse_upload(bad_file)


def test_missing_checkpoint_artifacts_fail_explicitly(tmp_path):
    with pytest.raises(FileNotFoundError, match="RUN_CONFIG"):
        load_application_pair(CONFIG, tmp_path)


@pytest.mark.skipif(not (PHASE8 / "RUN_CONFIG.json").is_file(), reason="Phase 8 artifacts are local")
def test_mismatched_training_scaler_is_rejected(tmp_path):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    pair = config["checkpoint_pairs"]["default"]
    other = config["checkpoint_pairs"]["xjtu_verification"]["gru"]
    pair["gru"].update(scalers=other["scalers"], scalers_sha256=other["scalers_sha256"])
    modified = tmp_path / "mismatched.json"
    modified.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Checkpoint, scaler, fold"):
        load_application_pair(modified, PHASE8)


@pytest.mark.skipif(not (ROOT / "outputs/phase_10/examples/example_xjtu_bearing.csv").is_file(),
                    reason="Real upload examples are local")
def test_real_raw_uploads_reproduce_phase9_and_preserve_feature_registry():
    receipt = verify()
    assert receipt["feature_registry_sha256"] == FEATURE_SET_SHA256
    assert receipt["checkpoint_and_scaler_pairs_verified"] == 126
    assert receipt["held_out_replays"]["default"]["fold"] == "fold_01"
    assert receipt["held_out_replays"]["xjtu_verification"]["fold"] == "fold_07"
    for evidence in receipt["held_out_replays"].values():
        for model, length in (("lstm", 20), ("gru", 10)):
            item = evidence["models"][model]
            assert item["shape"] == (1, length, 48)
            assert item["elapsed_seconds"] == 1740
            assert item["minutes"] >= 0
            assert item["minutes"] == item["scaled_prediction"] * item["target_scale_minutes"]
