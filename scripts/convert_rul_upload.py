"""Export an unlabeled causal upload from the frozen Phase 4 harmonization grid."""
import argparse
import csv
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from dashboard.artifact_io import digest_file, json_file, raw_snapshot_path, read_snapshot, within
from dashboard.predictor import COLUMNS, INTERVAL, SAMPLES, SEQUENCE_LENGTHS


def export_upload(root, bearing, elapsed, snapshots, destination):
    if snapshots < max(SEQUENCE_LENGTHS.values()):
        raise ValueError(f"Export at least {max(SEQUENCE_LENGTHS.values())} snapshots.")
    directory = root / "data/processed/phase_1_4"
    manifest = json_file(directory / "dataset.json")
    matrix = within(directory, manifest["matrix"])
    digest_file(matrix, manifest["matrix_sha256"])
    fields = ["bearing_id", "dataset_source", "original_bearing_id", "condition", "snapshot_file", "elapsed_seconds"]
    grid = pd.read_csv(matrix, usecols=fields)
    history = grid.loc[grid.bearing_id.eq(bearing) & grid.elapsed_seconds.le(elapsed)].sort_values("elapsed_seconds")
    history = history.tail(snapshots)
    expected = list(range(elapsed - INTERVAL * (snapshots - 1), elapsed + 1, INTERVAL))
    if history.elapsed_seconds.tolist() != expected:
        raise ValueError("The chosen bearing and timestamp need a full consecutive history on the frozen grid.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        try:
            for record in history.itertuples(index=False):
                signal = read_snapshot(raw_snapshot_path(root, record), record.dataset_source, SAMPLES)
                writer.writerows((int(record.elapsed_seconds), float(h), float(v)) for h, v in signal)
        except Exception:
            stream.close()
            destination.unlink()
            raise
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bearing", required=True, help="Canonical integrated bearing ID")
    parser.add_argument("--elapsed-seconds", required=True, type=int, help="Latest timestamp on the frozen grid")
    parser.add_argument("--snapshots", type=int, default=max(SEQUENCE_LENGTHS.values()))
    parser.add_argument("--output", required=True, type=Path, help="New CSV path")
    args = parser.parse_args()
    try:
        export_upload(ROOT, args.bearing, args.elapsed_seconds, args.snapshots, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote {args.snapshots * SAMPLES:,} vibration rows to {args.output}")


if __name__ == "__main__":
    main()
