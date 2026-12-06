"""Build fixed48 observations at a common vibration and sequence cadence."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from zlib import crc32

import numpy as np
import pandas as pd

from bearing_rul.data.xjtu_loader import load_vibration_csv
from bearing_rul.features.fixed_features import FEATURE_NAMES, extract_fixed_features

STEP_SECONDS = 60
SIGNAL_LENGTH = 2560
META_COLUMNS = (
    "bearing_id", "dataset_source", "original_bearing_id", "condition", "speed_rpm", "load_n",
    "observation_index", "elapsed_seconds", "recorded_clock_seconds", "clock_status",
    "failure_elapsed_seconds", "rul_minutes", "snapshot_file",
)
COLUMNS = (*META_COLUMNS, *FEATURE_NAMES)
PRONOSTIA_CONDITIONS = {1: (1800, 4000), 2: (1650, 4200), 3: (1500, 5000)}
XJTU_CONDITIONS = {"35Hz12kN": (2100, 12000), "37.5Hz11kN": (2250, 11000), "40Hz10kN": (2400, 10000)}
# Official learning-set durations and the NASA Training_set.zip vibration inventory.
PRONOSTIA_COUNTS = {
    "Bearing1_1": 2803, "Bearing1_2": 871, "Bearing2_1": 911,
    "Bearing2_2": 797, "Bearing3_1": 515, "Bearing3_2": 1637,
}


@dataclass(frozen=True)
class History:
    source: str
    original_id: str
    condition: str
    speed_rpm: int
    load_n: int
    interval: int
    folder: Path
    count: int
    checksums: tuple[int, ...] = ()

    @property
    def bearing_id(self) -> str:
        return f"{self.source}:{self.original_id}"

    def filename(self, step: int) -> str:
        if self.source == "PRONOSTIA":
            return f"acc_{step + 1:05d}.csv"
        return f"{step + 1}.csv"


def history_inventory(xjtu_root, xjtu_baseline, pronostia_root, training_archive):
    histories = []
    for (condition, bearing), part in xjtu_baseline.groupby(["condition", "bearing_id"], sort=True):
        histories.append(History(
            "XJTU-SY", bearing, condition, *XJTU_CONDITIONS[condition], 60,
            xjtu_root / condition / bearing, len(part),
        ))
    archive_crc = {}
    if training_archive is not None:
        with ZipFile(training_archive) as archive:
            archive_crc = {item.filename: item.CRC for item in archive.infolist()}
    for bearing, count in PRONOSTIA_COUNTS.items():
        condition = int(bearing[7])
        checksums = tuple(
            archive_crc[f"Learning_set/{bearing}/acc_{i:05d}.csv"]
            for i in range(1, count + 1)
        ) if archive_crc else ()
        histories.append(History(
            "PRONOSTIA", bearing, f"condition_{condition}", *PRONOSTIA_CONDITIONS[condition],
            10, pronostia_root / bearing, count, checksums,
        ))
    return histories


def load_pronostia_snapshot(path, expected_crc=None):
    content = path.read_bytes()
    if expected_crc is not None and crc32(content) != expected_crc:
        raise ValueError(f"{path}: file differs from official learning archive")
    delimiter = ";" if b";" in content.split(b"\n", 1)[0] else ","
    values = pd.read_csv(BytesIO(content), sep=delimiter, header=None, dtype=np.float64).to_numpy()
    if values.shape != (SIGNAL_LENGTH, 6) or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected 2560 finite rows of clock and acceleration")
    clock = values[0, :4]
    if (clock < 0).any() or (clock >= [24, 60, 60, 1_000_000]).any():
        raise ValueError(f"{path}: invalid snapshot clock")
    return values[:, 4:6], float(clock @ [3600, 60, 1, 1e-6])


def acquisition_timeline(clock_seconds, interval, *, verified_files=False):
    """Keep the original clock and permit isolated archive-verified clock glitches."""
    clock = np.asarray(clock_seconds, dtype=np.float64)
    if clock.ndim != 1 or len(clock) < 2 or not np.isfinite(clock).all():
        raise ValueError("Invalid acquisition clock")
    nominal = np.arange(len(clock)) * interval
    actual = clock - clock[0]
    actual += np.rint((nominal - actual) / 86400) * 86400
    off_grid = np.abs(actual - nominal) > 0.01
    bad = np.flatnonzero(off_grid)
    if len(bad):
        runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
        if not verified_files or off_grid[-1] or max(map(len, runs)) > 2:
            raise ValueError(f"Unverified clock discontinuity at indices {bad.tolist()}")
    return nominal, off_grid


def minute_labels(elapsed_seconds, failure_elapsed_seconds):
    elapsed = np.asarray(elapsed_seconds, dtype=np.float64)
    rul = (failure_elapsed_seconds - elapsed) / 60.0
    if (not np.isfinite(rul).all() or (rul < 0).any() or
            (np.diff(elapsed) <= 0).any()):
        raise ValueError("Invalid chronology or failure endpoint")
    return rul


def extract_history(history):
    expected = [history.filename(i) for i in range(history.count)]
    pattern = "acc_*.csv" if history.source == "PRONOSTIA" else "*.csv"
    observed = {path.name for path in history.folder.glob(pattern)}
    manifest = {
        "dataset_source": history.source, "bearing_id": history.bearing_id,
        "original_bearing_id": history.original_id, "condition": history.condition,
        "speed_rpm": history.speed_rpm, "load_n": history.load_n,
        "original_snapshot_count": len(observed), "retained_snapshot_count": 0,
        "recording_interval_seconds": history.interval, "recorded_lifetime_minutes": None,
        "feature_count": 0, "missing_value_count": None,
        "failure_endpoint_status": "unverified", "training_eligible": False,
        "clock_anomaly_files": "", "endpoint_peak_g": None, "issue": "",
    }
    try:
        if observed != set(expected):
            raise ValueError(f"{history.folder}: missing={sorted(set(expected) - observed)}, "
                             f"unexpected={sorted(observed - set(expected))}")
        clocks, features = [], []
        for i, name in enumerate(expected):
            path = history.folder / name
            if history.source == "PRONOSTIA":
                signal, clock = load_pronostia_snapshot(path, history.checksums[i] if history.checksums else None)
            else:
                signal, clock = load_vibration_csv(path), None
                if signal.shape != (32768, 2):
                    raise ValueError(f"{path}: expected 32768 two-channel samples")
            clocks.append(clock)
            features.append(extract_fixed_features(signal[:SIGNAL_LENGTH]))
        elapsed = np.arange(history.count) * history.interval
        anomalies = np.zeros(history.count, dtype=bool)
        if history.source == "PRONOSTIA":
            elapsed, anomalies = acquisition_timeline(clocks, history.interval,
                                                      verified_files=bool(history.checksums))
        statuses = np.where(anomalies, "archive_verified_index", "recorded_clock_verified")
        if history.source == "XJTU-SY":
            statuses[:] = "documented_index"
        rul = minute_labels(elapsed, elapsed[-1])
        metadata = pd.DataFrame({
            "bearing_id": history.bearing_id, "dataset_source": history.source,
            "original_bearing_id": history.original_id, "condition": history.condition,
            "speed_rpm": history.speed_rpm, "load_n": history.load_n,
            "observation_index": np.arange(history.count), "elapsed_seconds": elapsed,
            "recorded_clock_seconds": np.asarray(clocks, dtype=np.float64), "clock_status": statuses,
            "failure_elapsed_seconds": elapsed[-1], "rul_minutes": rul, "snapshot_file": expected,
        })
        native = pd.concat([metadata, pd.DataFrame(features)], axis=1)
        retained = native.loc[native.elapsed_seconds % STEP_SECONDS == 0].reset_index(drop=True)
        manifest.update(retained_snapshot_count=len(retained), recorded_lifetime_minutes=rul[0],
                        feature_count=len(FEATURE_NAMES), missing_value_count=0,
                        failure_endpoint_status="complete_original_terminal_snapshot",
                        training_eligible=True, endpoint_peak_g=float(np.abs(signal).max()),
                        clock_anomaly_files=" ".join(np.array(expected)[anomalies]))
        return retained, native, manifest
    except (OSError, ValueError, RuntimeError) as error:
        manifest["issue"] = str(error)
        return None, None, manifest


def validate_matrix(frame):
    if frame.empty or tuple(frame.columns) != COLUMNS:
        raise ValueError("Integrated matrix does not match the fixed48 columns and order")
    numeric = ["speed_rpm", "load_n", "observation_index", "elapsed_seconds",
               "failure_elapsed_seconds", "rul_minutes", *FEATURE_NAMES]
    if (frame.drop(columns="recorded_clock_seconds").isna().any().any() or
            not np.isfinite(frame[numeric].to_numpy(dtype=np.float64)).all()):
        raise ValueError("Missing or non-finite integrated observations")
    pronostia = frame.dataset_source.eq("PRONOSTIA")
    if (not set(frame.dataset_source) <= {"XJTU-SY", "PRONOSTIA"} or
            not np.isfinite(frame.loc[pronostia, "recorded_clock_seconds"].to_numpy(dtype=float)).all() or
            frame.loc[~pronostia, "recorded_clock_seconds"].notna().any()):
        raise ValueError("Invalid source or recorded clock")
    if frame.duplicated(["bearing_id", "observation_index"]).any():
        raise ValueError("Duplicate observation")
    if not frame.bearing_id.eq(frame.dataset_source + ":" + frame.original_bearing_id).all():
        raise ValueError("Invalid globally unique bearing identity")
    for bearing, part in frame.groupby("bearing_id", sort=False):
        identity = ["dataset_source", "original_bearing_id", "condition", "speed_rpm", "load_n",
                    "failure_elapsed_seconds"]
        if (part[identity].nunique() != 1).any():
            raise ValueError(f"{bearing}: inconsistent bearing metadata")
        elapsed = part.elapsed_seconds.to_numpy()
        interval = 10 if part.dataset_source.iloc[0] == "PRONOSTIA" else 60
        failure = part.failure_elapsed_seconds.iloc[0]
        if (not np.array_equal(elapsed, np.arange(len(part)) * STEP_SECONDS) or
                not np.array_equal(elapsed, part.observation_index.to_numpy() * interval) or
                not 0 <= failure - elapsed[-1] < STEP_SECONDS or failure % interval or
                not np.allclose(part.rul_minutes, minute_labels(elapsed, failure), rtol=0, atol=1e-10)):
            raise ValueError(f"{bearing}: invalid chronological steps or minute RUL")


def build_matrix(histories, workers):
    if workers == 1:
        results = list(map(extract_history, histories))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(extract_history, histories))
    retained = [part for part, _, _ in results if part is not None]
    native_pronostia = [raw for _, raw, meta in results
                       if raw is not None and meta["dataset_source"] == "PRONOSTIA"]
    frame = pd.concat(retained, ignore_index=True) if retained else pd.DataFrame(columns=COLUMNS)
    if not frame.empty:
        validate_matrix(frame)
    native = pd.concat(native_pronostia, ignore_index=True) if native_pronostia else pd.DataFrame(columns=COLUMNS)
    return frame, native, pd.DataFrame([meta for _, _, meta in results])
