"""Reproduce the source fingerprints stored by the original experiment runners."""
from hashlib import sha256

from experiments import ROOT

PILOT_TRAINER = "src/bearing_rul/phase5_training.py"
STEP_TRAINER = "src/bearing_rul/phase6_training.py"
SAMPLING_STRATEGIES = "src/bearing_rul/phase7_sampling.py"
PILOT_RUNNER = "scripts/run_phase5_training.py"

_RELOCATED_SOURCES = {
    PILOT_RUNNER: "experiments/initial_training/run_training.py",
    PILOT_TRAINER: "src/bearing_rul/training/pilot_training.py",
    STEP_TRAINER: "src/bearing_rul/training/step_training.py",
    SAMPLING_STRATEGIES: "src/bearing_rul/training/sampling_strategies.py",
}


def historical_source_sha256(recorded_path):
    """Hash current source under its original path and import spelling."""
    content = (ROOT / _RELOCATED_SOURCES.get(recorded_path, recorded_path)).read_bytes()
    if recorded_path in (PILOT_RUNNER, STEP_TRAINER):
        content = content.replace(
            b"from bearing_rul.training.pilot_training import ",
            b"from bearing_rul.phase5_training import ",
        )
    if recorded_path == PILOT_RUNNER:
        content = content.replace(
            b"from experiments import ROOT\nfrom experiments.provenance import PILOT_RUNNER, PILOT_TRAINER, historical_source_sha256",
            b'ROOT = Path(__file__).resolve().parents[1]\nsys.path.insert(0, str(ROOT / "src"))',
        ).replace(
            b"from scripts.train import ", b"from train import ",
        ).replace(
            b"file: historical_source_sha256(file)\n            for file in (PILOT_RUNNER, PILOT_TRAINER,",
            b'file: sha256_file(ROOT / file)\n            for file in ("scripts/run_phase5_training.py", "src/bearing_rul/phase5_training.py",',
        )
    return sha256(content).hexdigest()
