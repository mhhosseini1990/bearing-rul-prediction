"""Recompute historical XJTU-SY metrics from saved predictions."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.baseline.evaluate_models import main  # noqa: E402


if __name__ == "__main__":
    main()
