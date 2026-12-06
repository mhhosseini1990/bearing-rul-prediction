"""Assemble the verified Phase 8 checkpoint index and Phase 9 scoring contract."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.final_evaluation.train_models import OUTPUT, FinalStudy, atomic_json, job_dir, job_key, load_json
from bearing_rul.evaluation.bearing_metrics import evaluate_per_bearing_minutes


def audit_and_index(output, study, records):
    rows, folds, bearings, histories = [], [], [], []
    sources = study.frame.drop_duplicates("bearing_id").set_index("bearing_id").dataset_source
    for job in study.jobs:
        fold, model, seed = job
        record = records[job_key(job)]
        if record["status"] != "completed":
            raise ValueError(f"{job_key(job)} is {record['status']}: {record.get('last_error')}")
        source = job_dir(output, job)
        metadata = load_json(source / "job.json")
        verify = load_json(source / "verification.json")
        if metadata["identity"] != study.identity(job) or verify["status"] != "passed":
            raise ValueError(f"{job_key(job)} failed the checkpoint index identity audit")
        artifact = verify["artifact_sha256"]
        row = {
            "fold": fold, "model": model, "seed": seed, "sampler": "A", "device": metadata["device"],
            "checkpoint": (source / "checkpoint.pt").relative_to(output).as_posix(),
            "checkpoint_sha256": artifact["checkpoint.pt"],
            "scalers": (source / "scalers.json").relative_to(output).as_posix(),
            "scalers_sha256": artifact["scalers.json"], "fold_sha256": metadata["identity"]["fold_sha256"],
            "settings_sha256": metadata["identity"]["settings_sha256"], "plan_sha256": study.plan_hash,
            "dataset_sha256": study.plan["dataset_sha256"], "feature_registry_sha256": study.plan["feature_registry_sha256"],
            "outer_bearing_reserved": study.folds[fold]["test"][0], "minimum_scoring_minute": study.minute,
            "best_step": verify["best_step"], "verification": verify["status"],
        }
        rows.append(row)
        selection = {key: value for key, value in row.items() if key != "outer_bearing_reserved"}
        pred = pd.read_csv(source / "validation_predictions.csv", float_precision="round_trip")
        per = evaluate_per_bearing_minutes(pred, actual_col="rul_minutes", pred_col="predicted_rul_minutes")
        np.testing.assert_allclose(
            [per.mae_minutes.mean(), per.rmse_minutes.mean()],
            [verify["validation_macro_mae_minutes"], verify["validation_macro_rmse_minutes"]],
        )
        if set(per.bearing_id) != set(study.folds[fold]["val"]) or len(per) != 2:
            raise ValueError("Checkpoint selection ledger must have exactly the two fold-local validation bearings")
        sides = per.assign(dataset_source=per.bearing_id.map(sources), **selection)
        bearings.append(sides)
        error = pred.predicted_rul_minutes - pred.rul_minutes
        folds.append({
            "fold": fold, "model": model, "seed": seed, "best_step": verify["best_step"],
            "windows": len(pred), "validation_bearing_macro_mae_minutes": per.mae_minutes.mean(),
            "validation_bearing_macro_rmse_minutes": per.rmse_minutes.mean(),
            "validation_window_pooled_mae_minutes": error.abs().mean(),
            "validation_window_pooled_rmse_minutes": np.sqrt(error.pow(2).mean()),
            "runtime_seconds": verify["runtime_seconds"],
        })
        histories.append(pd.read_csv(source / "history.csv").assign(**{
            "fold": fold, "model": model, "seed": seed,
        }))
    return pd.DataFrame(rows), pd.DataFrame(folds), pd.concat(bearings, ignore_index=True), pd.concat(
        histories, ignore_index=True,
    )


def save_figures(output, results, histories):
    plots = output / "figures"
    plots.mkdir(exist_ok=True)
    colors = {"gru": "#A54F2C", "lstm": "#24628C"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    for ax, (model, group) in zip(axes, results.groupby("model")):
        for marker, (seed, part) in zip(("o", "s", "^"), group.groupby("seed")):
            ax.scatter(part.fold.str[-2:], part.validation_bearing_macro_mae_minutes,
                       color=colors[model], marker=marker, s=30, alpha=0.8, label=f"Seed {seed}")
        ax.set(title=model.upper(), ylabel="Validation MAE (min)", ylim=(0, None))
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("LOBO fold")
    axes[0].legend(frameon=False, ncol=3)
    fig.suptitle("Selected checkpoints · Equal-weight validation bearings")
    fig.savefig(plots / "validation_mae_by_fold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (model, group) in zip(axes, histories.groupby("model")):
        medians = group.groupby("step")[["training_sampled_mae_minutes", "validation_macro_mae_minutes"]].median()
        ax.plot(medians.index, medians.training_sampled_mae_minutes, c=colors[model], ls="-",
                label="Sampled training MAE")
        ax.plot(medians.index, medians.validation_macro_mae_minutes, c="#444444", ls="--",
                label="Validation bearing-macro MAE")
        ax.set(title=model.upper(), xlabel="Optimizer step", ylim=(0, None))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Median MAE across runs (min)")
    axes[1].legend(frameon=False)
    fig.suptitle("Training and validation trajectories")
    fig.savefig(plots / "training_and_validation_mae.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def summarize(output):
    study = FinalStudy()
    manifest = load_json(output / "RUN_MANIFEST.json")
    if manifest["plan_sha256"] != study.plan_hash:
        raise ValueError("Manifest provenance differs from the frozen Phase 8 plan")
    records = manifest["jobs"]
    failures = [record for record in records.values() if record["status"] == "failed"]
    pd.DataFrame(
        [{key: row.get(key) for key in ("fold", "model", "seed", "status", "last_error")} for row in failures],
        columns=["fold", "model", "seed", "status", "last_error"],
    ).to_csv(output / "FAILED_CHECKPOINT_CHECKS.csv", index=False)
    index, folds, bearings, histories = audit_and_index(output, study, records)
    index.to_csv(output / "CHECKPOINT_INDEX.csv", index=False)
    bearings.to_csv(output / "FOLD_LOCAL_SELECTION_LEDGER.csv", index=False)
    bearings.to_csv(output / "PER_BEARING_VALIDATION_RESULTS.csv", index=False)
    folds.to_csv(output / "VALIDATION_METRICS_BY_RUN.csv", index=False)
    folds.groupby("model", as_index=False).agg(
        completed_runs=("seed", "size"), validation_macro_mae_minutes=("validation_bearing_macro_mae_minutes", "mean"),
        validation_macro_rmse_minutes=("validation_bearing_macro_rmse_minutes", "mean"),
        median_best_step=("best_step", "median"), training_seconds_sum=("runtime_seconds", "sum"),
    ).to_csv(output / "VALIDATION_SUMMARY.csv", index=False)
    bearings.groupby(["model", "dataset_source"], as_index=False).agg(
        validation_bearing_assignments=("bearing_id", "size"), distinct_bearings=("bearing_id", "nunique"),
        mean_per_bearing_mae_minutes=("mae_minutes", "mean"), mean_per_bearing_rmse_minutes=("rmse_minutes", "mean"),
    ).to_csv(output / "VALIDATION_BY_SOURCE.csv", index=False)
    save_figures(output, folds, histories)
    atomic_json(output / "PHASE_9_EVALUATION_PREPARATION.json", {
        "status": "Ready for separate Phase 9 execution. Phase 8 performed no outer-test scoring.",
        "checkpoint_index": "CHECKPOINT_INDEX.csv", "selection_ledger": "FOLD_LOCAL_SELECTION_LEDGER.csv",
        "verification": "CHECKPOINT_VERIFICATION.csv", "failed_verifications": "FAILED_CHECKPOINT_CHECKS.csv",
        "plan_sha256": study.plan_hash, "dataset_sha256": study.plan["dataset_sha256"],
        "lobo_sha256": study.plan["lobo_sha256"], "feature_registry_sha256": study.plan["feature_registry_sha256"],
        "feature_names": study.plan["feature_names"], "seeds": study.seeds, "rul_unit": "minutes",
        "prediction_schema": [
            "fold", "model", "seed", "bearing_id", "dataset_source", "elapsed_seconds",
            "rul_minutes", "predicted_rul_minutes",
        ],
        "common_timestamps": {
            "elapsed_minute_inclusive": study.minute, "expected_grid_seconds": 60,
            "sequence_length_by_model": {model: config["sequence_length"] for model, config in study.settings.items()},
            "rule": "Build causal windows separately for each architecture with the saved fold scaler. Keep the "
                    "intersection of eligible end timestamps starting at elapsed minute 29 for the same bearing "
                    "and seed. Require identical labels and timestamps before scoring. Report exclusions and "
                    "fail when a bearing has no matched windows.",
        },
        "metric_support": {
            "reference_implementation": "src/bearing_rul/evaluation/bearing_metrics.py",
            "per_bearing": "Compute MAE and RMSE in minutes on matched timestamps for each model, seed and bearing.",
            "primary_equal_bearing": "Average per-bearing MAE and RMSE over the 21 bearings with equal weights, "
                                     "then summarize the three seeds. Report each seed separately.",
            "secondary_pooled_windows": "Compute pooled MAE and RMSE from raw residuals over matched windows.",
            "dataset_source": "Report per-bearing results and equal-bearing means separately for XJTU-SY and PRONOSTIA.",
            "paired_comparison": "Pair architectures on seed, outer bearing, and elapsed timestamp.",
            "statistical_benchmark": "Use saved training_lifetimes_minutes per fold and the existing conditional "
                                      "mean residual-lifetime benchmark on the identical outer scoring timestamps.",
        },
        "validation_provenance_limit": "The original cohort was used during development across folds. Outer "
                                       "evaluation on this cohort remains development-informed.",
    })
    print(f"Prepared {len(index)} verified checkpoints and {len(bearings)} fold-local validation scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    summarize(parser.parse_args().output)
