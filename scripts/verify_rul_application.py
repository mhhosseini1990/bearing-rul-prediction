"""Verify raw-upload application predictions against frozen held-out evidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from bearing_rul.features.fixed_features import FEATURE_NAMES, FEATURE_SET_SHA256
from dashboard.artifact_io import DEMO_ATOL, DEMO_RTOL, digest_file, json_file, read_evaluation, read_features, within
from dashboard.predictor import extract_upload_features, load_application_pair, parse_upload, predict_upload

PHASE8 = ROOT / "outputs/phase_8"
PHASE10 = ROOT / "outputs/phase_10"
CONFIG = ROOT / "configs/experiments/rul_prediction_application.json"
EXAMPLES = {"default": "example_pronostia_bearing.csv", "xjtu_verification": "example_xjtu_bearing.csv"}


def verify():
    dataset, metadata = read_features(ROOT / "data/processed/phase_1_4")
    tables, summary, errors = read_evaluation(ROOT / "outputs/phase_9")
    if errors:
        raise ValueError(f"Phase 9 verification errors: {errors}")
    rows = pd.read_csv(PHASE8 / "CHECKPOINT_INDEX.csv").to_dict("records")
    if len(rows) != 126 or any(row["verification"] != "passed" for row in rows):
        raise ValueError("The frozen Phase 8 index must contain 126 verified runs.")
    for row in rows:
        for key in ("checkpoint", "scalers"):
            digest_file(within(PHASE8, row[key]), row[f"{key}_sha256"])
    config = json_file(CONFIG)
    if any(entry not in rows for pair in config["checkpoint_pairs"].values() for entry in pair.values()):
        raise ValueError("A configured checkpoint differs from the frozen Phase 8 index.")
    receipt = {
        "status": "passed", "model_tolerance": {"atol_minutes": DEMO_ATOL, "rtol": DEMO_RTOL},
        "feature_tolerance": {"atol": 1e-12, "rtol": 1e-12},
        "checkpoint_and_scaler_pairs_verified": len(rows),
        "phase9_tables_matching_receipt_hashes": sorted(tables.keys() - {"alignment"}),
        "phase9_schema_checked_alignment": "alignment" in tables,
        "phase9_prediction_rows": summary["neural_predictions"],
        "feature_registry_sha256": FEATURE_SET_SHA256, "matrix_sha256": metadata["matrix_sha256"],
        "held_out_replays": {},
    }
    predictions = tables["neural_timeseries"]
    for case, filename in EXAMPLES.items():
        path = PHASE10 / "examples" / filename
        checkpoints = load_application_pair(CONFIG, PHASE8, case=case)
        provenance = config["checkpoint_pairs"][case]["lstm"]
        bearing = provenance["outer_bearing_reserved"]
        upload = parse_upload(path.read_bytes())
        timestamp = upload.timestamps[-1]
        history = dataset.loc[dataset.bearing_id.eq(bearing) & dataset.elapsed_seconds.isin(upload.timestamps)]
        np.testing.assert_array_equal(history.elapsed_seconds.to_numpy(), upload.timestamps)
        stored_features = history.loc[:, FEATURE_NAMES].to_numpy(dtype=float)
        recreated = extract_upload_features(upload)
        np.testing.assert_allclose(recreated, stored_features, atol=1e-12, rtol=1e-12)
        observed = predict_upload(upload, checkpoints)
        if observed != predict_upload(upload, checkpoints):
            raise ValueError(f"Inference was not reproducible for {case}.")
        for name, result in observed.items():
            saved = predictions.loc[
                predictions.bearing_id.eq(bearing) & predictions.elapsed_seconds.eq(timestamp)
                & predictions.model.eq(name) & predictions.fold.eq(provenance["fold"])
                & predictions.seed.eq(provenance["seed"])
                & predictions.checkpoint_sha256.eq(config["checkpoint_pairs"][case][name]["checkpoint_sha256"])
            ].predicted_rul_minutes.item()
            np.testing.assert_allclose(result["minutes"], saved, atol=DEMO_ATOL, rtol=DEMO_RTOL)
            result.update(saved_minutes=saved, difference_minutes=result["minutes"] - saved)
        receipt["held_out_replays"][case] = {
            "bearing": bearing, "fold": provenance["fold"], "seed": provenance["seed"],
            "csv": filename, "csv_sha256": digest_file(path), "timestamp_range_seconds": [upload.timestamps[0], timestamp],
            "snapshots": len(upload.timestamps), "max_feature_absolute_difference": float(abs(recreated - stored_features).max()),
            "models": observed,
        }
    receipt["xjtu_demo_using_fixed_default_pair"] = predict_upload(
        parse_upload((PHASE10 / "examples" / EXAMPLES["xjtu_verification"]).read_bytes()),
        load_application_pair(CONFIG, PHASE8),
    )
    return receipt


if __name__ == "__main__":
    receipt = verify()
    destination = PHASE10 / "FINAL_APPLICATION_INFERENCE_VERIFICATION.json"
    destination.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified raw CSV feature parity and four held-out predictions. Evidence: {destination}")
