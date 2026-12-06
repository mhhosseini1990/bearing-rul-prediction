Wavelet-based bearing remaining useful life prediction
=====================================================

This project compares LSTM and GRU estimates of rolling-bearing remaining useful
life (RUL) in minutes from two-channel vibration. The integrated experiment uses
15 XJTU-SY and six PRONOSTIA bearings. Each snapshot contributes 48 fixed wavelet,
time-domain and frequency-domain features. The 21 leave-one-bearing-out folds
use 18 training, two validation and one outer-test bearing. Scaling uses training
data only. Phase 9 compares both models and a train-only lifetime benchmark on
identical timestamps from elapsed minute 29, weighting bearings equally.

Repository layout
-----------------
dashboard/        Two-page Streamlit application, inference and artifact readers
src/bearing_rul/  Data handling, frozen features, models, training and metrics
experiments/      Baseline, pilot, optimization, sampling and final evaluation
scripts/          Data preparation, CSV conversion, baseline CLI and app checks
configs/          Frozen scientific and application configurations
docs/             Original academic files, methods, test plan and literature
data/             Local datasets and prepared matrices
outputs/          Local experiment checkpoints, predictions, reports and figures
tests/            Existing model, data, metric and application tests

Environment and installation
----------------------------
Use Python 3.11 for the CI environment. The refactor was checked locally with
Python 3.15.0, Streamlit 1.67.0, PyTorch 2.15.0, NumPy 2.5.4, pandas 2.3.3,
PyWavelets 1.10.0, Plotly 7.1.0 and pytest 9.1.1. CI installs the dev extra on
Ubuntu. The Windows commands below use the repository's existing virtual
environment. To install on a new Windows checkout:

  py -3.11 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -e ".[all]"

The source and trained artifacts are distributed separately. A Git checkout
alone does not supply the model files or saved evaluation evidence.

Restore application artifacts
-----------------------------
ARTIFACT_MANIFEST.json lists reviewed relative paths and SHA-256 values.
From a trusted local artifact bundle, copy the files in the prediction,
research and examples groups into the checkout at those exact relative paths,
including the configuration if absent. Verify each digest before launching.
Restore report_downloads to enable the full report list. The optional
historical_evidence group supplies the original XJTU-SY research panels.
The minimum bundle uses only the fold_01/seed_42 LSTM and GRU checkpoint/scaler
pairs, Phase 8 plan and validation summary, Phase 9 contract and tables, the
integrated bearing manifest, and the two example CSVs. The app does not need
the raw datasets, the feature matrix or the other 124 Phase 8 checkpoints.
Keep the complete research collection separately for scientific reproduction.

Launch and test
---------------
  .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false

Open http://127.0.0.1:8501. RUL Predictor opens first. Research & Results
contains the verified tables, bearing trajectories, and TXT report downloads.

  .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider

The full test suite uses the complete local scientific artifacts for its
saved-data checks. Some saved-data tests skip if those files are absent.

Vibration CSV
-------------
Use one CSV for one bearing with the exact header:

  elapsed_seconds,horizontal,vertical

Supply at least 20 consecutive snapshots, 2,560 ordered sample pairs per
snapshot, 60 seconds between acquisition timestamps, and acceleration in g
sampled at 25,600 Hz. Downloads and generation details are in
outputs/phase_10/STANDARD_CSV_FORMAT.txt. To make new copies:

  .\.venv\Scripts\python.exe scripts/convert_rul_upload.py --bearing "PRONOSTIA:Bearing1_1" --elapsed-seconds 1740 --snapshots 20 --output outputs/phase_10/regenerated_examples/example_pronostia_bearing.csv
  .\.venv\Scripts\python.exe scripts/convert_rul_upload.py --bearing "XJTU-SY:Bearing1_1" --elapsed-seconds 1740 --snapshots 20 --output outputs/phase_10/regenerated_examples/example_xjtu_bearing.csv

Example generation uses the original vibration histories and frozen integrated
grid. The default checkpoint pair predicts 78.35 min (LSTM) and 81.58 min
(GRU) on the provided PRONOSTIA CSV at elapsed minute 29.

Integrated research reproduction
--------------------------------
Run the module commands from the repository root. Read the acquisition and
partition constraints in docs/phase_1_4/ before rebuilding data. Preparation
writes generated output, so use a separate path for verification.

  .\.venv\Scripts\python.exe scripts/prepare_integrated_data.py --output outputs/integrated_preparation_reproduction

The following commands reproduce evaluation in a new directory without
training. They use the existing 126 Phase 8 checkpoint/scaler pairs and frozen
inputs. For metric verification alone, copy the existing Phase 9 outputs to a
scratch directory and run only verify_metrics with that directory as --output.

  .\.venv\Scripts\python.exe -m experiments.final_evaluation.evaluate_models --output outputs/integrated_evaluation_reproduction
  .\.venv\Scripts\python.exe -m experiments.final_evaluation.verify_metrics --output outputs/integrated_evaluation_reproduction

Phases 5–8 are organized under experiments/initial_training, optimization,
sampling and final_evaluation. Run a module with --help for its options.
See outputs/README.txt for the entry-point index and output preservation notes.

Historical XJTU-SY baseline
--------------------------
The original baseline uses five 9/3/3 bearing-disjoint folds and 30 checkpoints.
Read data/README.txt before preparing the original data. These historical
commands are separate from integrated LOBO:

  .\.venv\Scripts\python.exe scripts/prepare_data.py --validate
  .\.venv\Scripts\python.exe -m experiments.baseline.train_models --check-only
  .\.venv\Scripts\python.exe -m experiments.baseline.train_models --summary-only

scripts/train.py retains the historical trainer and shared baseline utilities.
scripts/evaluate.py recomputes the original metrics, and
scripts/reproduce_results.py reruns the original evaluation and maintenance
replay. Those two tools write baseline outputs.

Final results and limitations
-----------------------------
                         MAE (min)   RMSE (min)
LSTM                       347.37       405.42
GRU                        413.44       460.69
Lifetime benchmark         543.72       599.15

The evaluation is development-informed and uses accelerated laboratory
histories from two rigs. Long-lived cases can be underestimated, and estimates
near the recorded endpoint tend to be high. Independent validation for
industrial deployment remains pending. See
outputs/phase_9/PHASE_9_FINAL_EVALUATION_REPORT.txt and
outputs/phase_10/LIVE_DEMO_GUIDE.txt.
