Output directory index

The layout below documents the original XJTU-SY baseline. The integrated study and application additionally use phase_5/ through phase_10/. See ../README.txt for current commands and ../ARTIFACT_MANIFEST.json for runtime evidence.

Generated outputs

The final runner writes only to:

outputs/final/model/fixed48_direct_final/
  checkpoints/                         # exactly 30 when complete
  predictions_raw.csv
  predictions_common_range.csv         # primary step >= 29 evidence
  learning_curves.csv
  per_bearing_metrics.csv
  per_fold_metrics.csv
  per_condition_metrics.csv
  summary_by_seed.csv
  model_summary.csv
  paired_bearing_comparison.csv
  per_run_summary.csv
  split_manifest.json
  run_config.json
  LIMITATIONS.txt

Maintenance replay outputs are generated afterward under
outputs/final/maintenance_replay/. All outputs are Git-ignored. Historical
experiments were moved to the verified external research archive.

Integrated study commands
-------------------------
Run from the repository root with the documented environment. Use python -m
followed by the module name below. Modules that execute training or create
results are reproduction entry points; use separate output locations when
checking an existing experiment.

  experiments.initial_training.run_training       Phase 5 pilots
  experiments.initial_training.summarize_results  Phase 5 validation summary
  experiments.optimization.compare_datasets        Matched B/C runs
  experiments.optimization.search_parameters       Staged hyperparameter search
  experiments.optimization.diagnose_bearing        Long-bearing diagnostics
  experiments.optimization.summarize_results       Optimization summary
  experiments.sampling.compare_strategies          Sampling study
  experiments.sampling.summarize_results           Sampling summary
  experiments.final_evaluation.train_models        Phase 8 coordinator
  experiments.final_evaluation.index_checkpoints   Phase 8 index and validation
  experiments.final_evaluation.evaluate_models     Phase 9 frozen outer replay
  experiments.final_evaluation.verify_metrics      Independent Phase 9 checks

The evaluation runner imports summarize_results and plot_results in its own
package. Reproduction commands and artifact restoration are in ../README.txt.
The historical 30-checkpoint coordinator and maintenance replay are
experiments.baseline.train_models and experiments.baseline.replay_maintenance.
The baseline metric CLI remains available as scripts/evaluate.py.
