"""Verify Phase 7 artifacts, apply the pilot selection rule, and summarize exposure."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.sampling.compare_strategies import (
    KEY, METRIC, MODELS, OUTPUT, PHASE6, RECOMMENDATIONS, ROOT, SETTINGS, STRATEGIES, Study,
    directory, load_json, validate,
)
from experiments.initial_training.run_training import sha256_file

BANDS = ("0–<30", "30–<100", "100–<500", "500–<1000", "1000+")


def metrics(frame):
    observed = frame.rul_minutes.to_numpy()
    predicted = frame.predicted_rul_minutes.to_numpy()
    residual = predicted - observed
    return {
        "windows": len(frame), "actual_mean_minutes": observed.mean(), "prediction_mean_minutes": predicted.mean(),
        "bias_minutes": residual.mean(), "mae_minutes": np.abs(residual).mean(),
        "rmse_minutes": np.sqrt(np.square(residual).mean()), "fraction_underpredicted": (residual < 0).mean(),
    }


def compare_per_bearing_scores(predictions, saved):
    observed_bearings = set(predictions.bearing_id)
    if set(saved.bearing_id) != observed_bearings or len(saved) != len(observed_bearings):
        raise ValueError("Per-bearing score rows differ from the saved predictions")
    for row in saved.itertuples():
        recomputed = metrics(predictions.loc[predictions.bearing_id.eq(row.bearing_id)])
        np.testing.assert_allclose(
            [row.window_count, row.mae_minutes, row.rmse_minutes, row.bias_minutes],
            [recomputed[key] for key in ("windows", "mae_minutes", "rmse_minutes", "bias_minutes")],
        )


def assess_run(output, row, study, identity):
    dest = directory(output, row.fold, row.model, row.strategy, row.seed)
    history = pd.read_csv(dest / "history.csv")
    pred = pd.read_csv(dest / "validation_predictions.csv").assign(**identity)
    samples = pd.read_csv(dest / "window_sampling.csv.gz")
    train, val, secondary, scaler, scale, probabilities, _, groups = study.prepared(row.fold, row.model)
    np.testing.assert_array_equal(history.step, np.arange(study.budget["evaluation_steps"],
                                 study.budget["maximum_steps"] + 1, study.budget["evaluation_steps"]))
    if (row.best_step != int(history.loc[history[METRIC].idxmin(), "step"])
            or row.steps_run != study.budget["maximum_steps"]
            or not np.isfinite(history.select_dtypes("number")).to_numpy().all()
            or history.grad_norm_max.le(0).any()):
        raise ValueError(f"{dest}: invalid budget, checkpoint, or gradient history")
    sample_keys = ["bearing_id", "dataset_source", "elapsed_seconds", "rul_minutes"]
    pd.testing.assert_frame_equal(samples[sample_keys], train.trace[sample_keys], rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(samples.rul_training_group, groups)
    np.testing.assert_allclose(samples.probability, probabilities[row.strategy], rtol=1e-10)
    np.testing.assert_allclose(samples.probability.sum(), 1)
    size = study.configs[row.model]["batch_size"]
    np.testing.assert_array_equal(
        [samples.draws_at_checkpoint.sum(), samples.draws_at_budget.sum()],
        [row.best_step * size, row.steps_run * size],
    )
    if not (samples.draws_at_budget >= samples.draws_at_checkpoint).all():
        raise ValueError(f"{dest}: checkpoint draw counts are not a prefix")
    raw_exposure = pd.read_csv(dest / "training_exposure.csv").set_index("bearing_id")
    np.testing.assert_array_equal(samples.groupby("bearing_id").draws_at_budget.sum(), raw_exposure.samples_drawn)
    if row.strategy == "D":
        if (samples.probability.max() > study.settings["hybrid_max_window_ratio"] / len(samples) + 1e-12
                or samples.groupby("bearing_id").probability.sum().max()
                > study.settings["hybrid_max_bearing_mass"] + 1e-12):
            raise ValueError(f"{dest}: hybrid probability cap was exceeded")
    checkpoint = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=True)
    np.testing.assert_array_equal(checkpoint["feature_mean"], scaler.mean_)
    np.testing.assert_array_equal(checkpoint["feature_scale"], scaler.scale_)
    if checkpoint["target_scale_minutes"] != scale or checkpoint["best_step"] != row.best_step:
        raise ValueError(f"{dest}: inconsistent checkpoint preprocessing")
    config = checkpoint["settings"]
    model = MODELS[row.model](train.inputs.shape[-1], config["hidden_size"], config["num_layers"],
                              config["output_activation"])
    model.load_state_dict(checkpoint["state_dict"])
    for role, windows in (("checkpoint_selection", val), ("secondary_validation", secondary)):
        subset = pred.loc[pred.evaluation_role.eq(role)].reset_index(drop=True)
        pd.testing.assert_frame_equal(subset[KEY], windows.trace[KEY])
        replay, _, _ = validate(model, windows.loader(scale, 128), scale, config)
        np.testing.assert_allclose(replay, subset.predicted_rul_minutes, rtol=1e-6, atol=1e-7)
        if role == "checkpoint_selection":
            np.testing.assert_allclose(row.validation_macro_mae_minutes, metrics(subset)["mae_minutes"])
    per_bearing = pd.read_csv(dest / "per_bearing_validation.csv").assign(**identity)
    compare_per_bearing_scores(pred, per_bearing)
    return pred, per_bearing, samples, history


def sampling_tables(samples, identity, study):
    at_budget = samples.draws_at_budget.sum()
    at_checkpoint = samples.draws_at_checkpoint.sum()
    frame = samples.assign(
        minutes_band=pd.cut(samples.rul_minutes, [0, *study.settings["validation_rul_edges_minutes"], np.inf],
                            right=False, labels=BANDS),
    )
    rows = []
    for group in ("rul_training_group", "minutes_band"):
        for label, part in frame.groupby(group, observed=True):
            rows.append({
                **identity, "binning": group, "rul_group": str(label),
                "min_rul_minutes": part.rul_minutes.min(), "max_rul_minutes": part.rul_minutes.max(),
                "available_windows": len(part), "available_fraction": len(part) / len(frame),
                "expected_draw_fraction": part.probability.sum(),
                "checkpoint_draws": part.draws_at_checkpoint.sum(),
                "checkpoint_draw_fraction": part.draws_at_checkpoint.sum() / at_checkpoint,
                "budget_draws": part.draws_at_budget.sum(),
                "budget_draw_fraction": part.draws_at_budget.sum() / at_budget,
            })
    bearings = []
    for (bearing, source), part in frame.groupby(["bearing_id", "dataset_source"]):
        bearings.append({
            **identity, "bearing_id": bearing, "dataset_source": source,
            "available_windows": len(part), "available_fraction": len(part) / len(frame),
            "expected_draw_fraction": part.probability.sum(), "checkpoint_draws": part.draws_at_checkpoint.sum(),
            "budget_draws": part.draws_at_budget.sum(), "budget_draw_fraction": part.draws_at_budget.sum() / at_budget,
            "max_rul_minutes": part.rul_minutes.max(),
        })
    high = frame.rul_minutes >= study.settings["high_rul_minutes"]
    observed = frame.draws_at_budget / at_budget
    distinct = int((frame.draws_at_budget > 0).sum())
    distinct_at_checkpoint = int((frame.draws_at_checkpoint > 0).sum())
    high_part = frame.loc[high]
    diversity = {
        **identity, "available_windows": len(frame), "draws_at_budget": at_budget,
        "expected_kish_ess": 1 / np.square(frame.probability).sum(),
        "observed_budget_kish_ess": 1 / np.square(observed).sum(),
        "observed_checkpoint_kish_ess": 1 / np.square(frame.draws_at_checkpoint / at_checkpoint).sum(),
        "distinct_windows_budget": distinct, "coverage_budget": distinct / len(frame),
        "repeat_draw_fraction_budget": 1 - distinct / at_budget,
        "repeat_draw_fraction_checkpoint": 1 - distinct_at_checkpoint / at_checkpoint,
        "max_expected_bearing_share": max(row["expected_draw_fraction"] for row in bearings),
        "top_two_expected_bearing_share": sum(sorted((row["expected_draw_fraction"] for row in bearings),
                                                    reverse=True)[:2]),
        "max_window_to_uniform_ratio": frame.probability.max() * len(frame),
        "high_rul_available_fraction": high.mean(), "high_rul_expected_fraction": high_part.probability.sum(),
        "high_rul_observed_fraction": high_part.draws_at_budget.sum() / at_budget,
        "high_rul_checkpoint_fraction": high_part.draws_at_checkpoint.sum() / at_checkpoint,
    }
    return rows, bearings, diversity


def bias_tables(predictions, study):
    frame = predictions.assign(
        band=pd.cut(predictions.rul_minutes, [0, *study.settings["validation_rul_edges_minutes"], np.inf],
                    right=False, labels=BANDS),
    )
    rows = []
    columns = ["model", "strategy", "fold", "seed", "dataset_source", "bearing_id", "evaluation_role"]
    for labels, group in frame.groupby(columns, dropna=False):
        subsets = [(str(label), part) for label, part in group.groupby("band", observed=True)]
        subsets.extend([
            ("high ≥500", group.loc[group.rul_minutes.ge(study.settings["high_rul_minutes"])]),
            ("low ≤100", group.loc[group.rul_minutes.le(study.settings["low_rul_minutes"])]),
            ("endpoint ≤30", group.loc[group.rul_minutes.le(study.settings["near_endpoint_minutes"])]),
        ])
        rows.extend({**dict(zip(columns, labels)), "rul_band": band, **metrics(part)}
                    for band, part in subsets if len(part))
    return pd.DataFrame(rows)


def verify_phase6_prefix(row, history, study):
    candidate = next(item["candidate"] for item in load_json(RECOMMENDATIONS)["recommendations"]
                     if item["model"] == row.model)
    old_dir = PHASE6 / "runs" / candidate / row.fold / study.treatment / row.model / f"seed_{row.seed}"
    old_meta = load_json(old_dir / "job.json")
    active_fields = ("seed", "sequence_length", "hidden_size", "num_layers", "output_activation",
                     "optimizer", "learning_rate", "weight_decay", "batch_size", "loss",
                     "beta", "gradient_clip", "scheduler")
    config = study.metadata(row.fold, row.model, "A", row.seed)["settings"]
    if (any(old_meta["settings"][key] != config[key] for key in active_fields)
            or old_meta["scoring_minute"] != study.minute
            or old_meta["budget"]["evaluation_steps"] != study.budget["evaluation_steps"]):
        raise ValueError(f"Phase 6 reference is not comparable for {row.model}/{row.fold}/{row.seed}")
    prior = pd.read_csv(old_dir / "history.csv")
    matched = history.iloc[:len(prior)].reset_index(drop=True)
    cols = list(prior.columns.drop("elapsed_seconds"))
    np.testing.assert_allclose(prior[cols].to_numpy(), matched[cols].to_numpy(), rtol=1e-8, atol=1e-7)
    return {
        "model": row.model, "fold": row.fold, "seed": row.seed,
        "phase6_steps_compared": int(prior.step.iloc[-1]), "phase7_steps": row.steps_run,
        "max_validation_mae_difference_minutes": (prior[METRIC] - matched[METRIC]).abs().max(),
    }


def select(summary, study):
    results = []
    long_fold = summary.groupby("fold").validation_windows.max().idxmax()
    cfg = study.settings
    for model, runs in summary.groupby("model"):
        finalist = runs.confirmation_candidate.iloc[0]
        reference = runs.loc[runs.strategy.eq("A")].set_index(["fold", "seed"]).sort_index()
        other = runs.loc[runs.strategy.eq(finalist)].set_index(["fold", "seed"]).sort_index()
        pd.testing.assert_index_equal(reference.index, other.index)
        if len(reference) != len(study.pilots.folds) * len(study.seeds):
            raise ValueError(f"{model}: confirmation must cover all folds and seeds")
        delta = other[METRIC] - reference[METRIC]
        seed_delta = delta.groupby("seed").mean()
        fold_delta = delta.groupby("fold").mean()
        base_fold = reference[METRIC].groupby("fold").mean()
        short = fold_delta.drop(long_fold)
        reference_sd = float(reference[METRIC].groupby("fold").std().mean())
        finalist_sd = float(other[METRIC].groupby("fold").std().mean())
        high_ref = float(reference.loc[long_fold].high_rul_bias_minutes.mean())
        high_final = float(other.loc[long_fold].high_rul_bias_minutes.mean())
        short_guard = np.maximum(cfg["absolute_mae_tolerance_minutes"],
                                 cfg["short_bearing_relative_mae_tolerance"] * base_fold.loc[short.index])
        gates = {
            "minimum_relative_mae_gain": bool(delta.mean() <= -cfg["confirmation_min_relative_mae_gain"]
                                              * reference[METRIC].mean()),
            "confirmation_seed_replication": bool((seed_delta < 0).sum() >= 2
                                                  and seed_delta.drop(study.seeds[0]).mean() < 0),
            "long_bearing_mae": bool(fold_delta[long_fold] <= 0),
            "high_rul_underprediction": bool(abs(high_final) <= abs(high_ref)),
            "shorter_bearing_mae": bool((short <= short_guard).all()),
            "seed_stability": bool(finalist_sd <= reference_sd + max(cfg["seed_sd_absolute_tolerance_minutes"],
                                                                    cfg["seed_sd_relative_tolerance"] * reference_sd)),
        }
        selection = finalist if finalist != "A" and all(gates.values()) else "A"
        results.append({
            "model": model, "strategy": selection, "confirmed_candidate": finalist, "gates": gates,
            "reference_mean_mae_minutes": float(reference[METRIC].mean()),
            "candidate_mean_mae_minutes": float(other[METRIC].mean()),
            "candidate_delta_mae_minutes": float(delta.mean()),
            "candidate_fold_delta_mae_minutes": fold_delta.to_dict(),
            "candidate_seed_delta_mae_minutes": {str(seed): float(value) for seed, value in seed_delta.items()},
            "reference_mean_sd_across_seeds": reference_sd, "candidate_mean_sd_across_seeds": finalist_sd,
            "reference_high_rul_bias_minutes": high_ref, "candidate_high_rul_bias_minutes": high_final,
            "settings": dict(study.configs[model], training_sampler=STRATEGIES[selection]), "budget": study.budget,
        })
    return results


def final_protocol(output, study, selections):
    protocol = {
        "status": "Specified only. Final training and outer scoring have not started.",
        "evaluation_claim": "Development-informed LOBO on the existing cohort. Other folds' outer-test bearings "
                            "were available during global development, including pilot validation.",
        "independent_confirmation": "Freeze decisions before scoring a fresh, reserved run-to-failure cohort. "
                                    "Existing LOBO results alone cannot support a fully independent claim.",
        "immutable_lobo_config": study.pilots.provenance["lobo_config"],
        "lobo_sha256": study.pilots.provenance["lobo_sha256"],
        "feature_registry_sha256": study.pilots.provenance["feature_registry_sha256"],
        "integrated_matrix_sha256": study.pilots.provenance["integrated_sha256"],
        "rul_unit": "minutes", "treatment": study.treatment, "seeds": study.seeds,
        "seeds_policy": "Use all predefined seeds. No seed selection from outer outcomes.",
        "evaluation_start_elapsed_minute": study.minute,
        "fold_local_selection": {
            "partitions": "Use each frozen fold's train, two validation bearings and one isolated outer bearing.",
            "candidate_library": "Lock all four sampling formulas and fixed architecture-specific Phase 6 settings "
                                 "before final evaluation. Pilot winners are descriptive and carry no preference "
                                 "into other folds. Retain the Phase 6 settings as a declared development choice.",
            "sampling_config_path": str(SETTINGS.relative_to(ROOT)),
            "sampling_config_sha256": sha256_file(SETTINGS),
            "scaling_and_sampling": "Fit feature, target and sampling statistics exclusively on the current fold's "
                                    "training rows and training windows.",
            "checkpoint_selection": "Lowest equal-bearing MAE over both fold-local validation bearings, evaluated "
                                    "every 64 updates through 3840. Use the earliest tied checkpoint.",
            "strategy_selection": "For each fold and architecture, compare A through D on the same validation "
                                  "timestamps and seeds. Require at least 2% lower mean validation MAE than A, "
                                  "improvement on at least two of three seeds, per-bearing mean MAE within "
                                  "max(5 min, 10% of A), and average within-bearing seed SD within "
                                  "max(5 min, 20% of A). Select the lowest mean eligible MAE, tie order A, B, C, D. "
                                  "Retain A when no alternative qualifies.",
            "phase7_pilot_results": {result["model"]: result["strategy"] for result in selections},
            "required_audit": "Produce a fold/architecture/seed selection ledger with hashes and both validation "
                              "scores before evaluating outer bearings. Pilot validation scores, test outcomes, "
                              "and outer-bearing lifetime metadata are excluded from fold-local decisions.",
        },
        "final_scoring": "After selection is frozen, score each held-out bearing once per model and seed using "
                         "the selected fold-local checkpoint and preprocessing. Analyze both sources and aggregate "
                         "bearings with equal weight. Keep the train-only age benchmark on the same timestamps.",
        "planned_final_evaluations": 126,
    }
    for name, value in (("FINAL_TRAINING_PROTOCOL.json", protocol), ("SELECTED_MODEL_CONFIGURATIONS.json", selections)):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def figures(output, all_predictions, distribution, selections, study):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    primary = all_predictions.loc[all_predictions.evaluation_role.eq("checkpoint_selection")]
    stats = pd.DataFrame(distribution)
    colors = {"A": "#235A86", "B": "#AD4A26", "C": "#28795A", "D": "#73558C"}
    for result in selections:
        model = result["model"]
        refs = {model, "lifetime_baseline"}
        pred = primary.loc[primary.model.isin(refs) & (primary.seed.eq(42) | primary.seed.isna())]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, (fold, rows) in zip(axes, pred.groupby("fold")):
            baseline = rows.loc[rows.model.eq("lifetime_baseline")]
            ax.plot(baseline.elapsed_seconds / 60, baseline.rul_minutes, color="#202020", label="Actual")
            ax.plot(baseline.elapsed_seconds / 60, baseline.predicted_rul_minutes,
                    color="#666666", ls=":", label="Lifetime benchmark")
            for name, part in rows.loc[rows.model.eq(model)].groupby("strategy"):
                ax.plot(part.elapsed_seconds / 60, part.predicted_rul_minutes, color=colors[name],
                        ls={"A": "--", "B": "-.", "C": "-", "D": (0, (3, 1, 1, 1))}[name], label=name)
            ax.set(title=fold, xlabel="Elapsed operating age (min)", ylim=(0, None))
            ax.grid(alpha=0.2)
        axes[0].set_ylabel("Remaining life (min)")
        axes[-1].legend(frameon=False, ncol=2)
        fig.suptitle(f"{model.upper()} · Seed-42 checkpoints on common XJTU-SY validation timestamps")
        fig.savefig(folder / f"{model}_validation_trajectories.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
    for row_index, (model, rows) in enumerate(stats.loc[stats.seed.eq(42) & stats.binning.eq("minutes_band")].groupby("model")):
        for col_index, (fold, part) in enumerate(rows.groupby("fold")):
            ax = axes[row_index, col_index]
            grid = part.pivot(index="rul_group", columns="strategy", values="budget_draw_fraction").reindex(BANDS).fillna(0)
            for name in STRATEGIES:
                ax.plot(range(len(BANDS)), grid[name] * 100, marker={"A": "o", "B": "^", "C": "s", "D": "D"}[name],
                        color=colors[name], label=name)
            ax.set(title=f"{model.upper()} · {fold}", ylim=(0, None))
            ax.grid(alpha=0.2)
            if not col_index:
                ax.set_ylabel("Observed draw share (%)")
            if row_index == 1:
                ax.set_xticks(range(len(BANDS)), BANDS, rotation=25)
                ax.set_xlabel("Training RUL band (min)")
    axes[0, -1].legend(title="Strategy", frameon=False, ncol=2)
    maximum_share = stats.loc[stats.seed.eq(42) & stats.binning.eq("minutes_band"), "budget_draw_fraction"].max()
    axes[0, 0].set_ylim(0, maximum_share * 100 + 5)
    fig.suptitle("Training RUL exposure at the common update budget · Seed 42")
    fig.savefig(folder / "sampling_rul_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def summarize(output):
    study = Study()
    summary = pd.read_csv(output / "SAMPLING_STRATEGY_COMPARISON.csv")
    all_predictions = [pd.read_csv(output / "STATISTICAL_BENCHMARK_PREDICTIONS.csv")]
    all_bearings = [pd.read_csv(output / "STATISTICAL_BENCHMARK_RESULTS.csv")]
    compare_per_bearing_scores(all_predictions[0], all_bearings[0])
    distributions, bearing_shares, diversity, prefix = [], [], [], []
    for row in summary.itertuples(index=False):
        identity = {key: getattr(row, key) for key in ("model", "strategy", "fold", "seed")}
        predictions, per_bearing, samples, history = assess_run(output, row, study, identity)
        all_predictions.append(predictions)
        all_bearings.append(per_bearing)
        groups, bearings, extras = sampling_tables(samples, identity, study)
        distributions.extend(groups)
        bearing_shares.extend(bearings)
        diversity.append(extras)
        if row.strategy == "A":
            prefix.append(verify_phase6_prefix(row, history, study))
    predictions = pd.concat(all_predictions, ignore_index=True)
    per_bearing = pd.concat(all_bearings, ignore_index=True)
    predictions.to_csv(output / "VALIDATION_PREDICTIONS.csv", index=False)
    per_bearing.to_csv(output / "PER_BEARING_VALIDATION_RESULTS.csv", index=False)
    pd.DataFrame(prefix).to_csv(output / "PHASE6_REFERENCE_PREFIX_VERIFICATION.csv", index=False)
    pd.DataFrame(distributions).to_csv(output / "RUL_DISTRIBUTION_ANALYSIS.csv", index=False)
    pd.DataFrame(bearing_shares).to_csv(output / "SAMPLING_BY_BEARING.csv", index=False)
    pd.DataFrame(diversity).to_csv(output / "SAMPLING_DIVERSITY.csv", index=False)
    bias_tables(predictions, study).to_csv(output / "PREDICTION_BIAS_ANALYSIS.csv", index=False)
    selections = select(summary, study)
    screen_scope = per_bearing.loc[per_bearing.seed.eq(study.seeds[0]) | per_bearing.seed.isna()]
    confirmed_mask = per_bearing.model.eq("lifetime_baseline")
    for selected in selections:
        confirmed_mask |= per_bearing.model.eq(selected["model"]) & per_bearing.strategy.isin(
            ("A", selected["confirmed_candidate"]),
        )
    scoped = pd.concat([
        screen_scope.assign(comparison_scope="seed_42_screen"),
        per_bearing.loc[confirmed_mask].assign(comparison_scope="three_seed_confirmation"),
    ], ignore_index=True)
    scoped.groupby(["comparison_scope", "model", "strategy", "dataset_source"], dropna=False).agg(
        bearing_seed_results=("bearing_id", "size"), distinct_bearings=("bearing_id", "nunique"),
        mean_bearing_mae_minutes=("mae_minutes", "mean"), mean_bearing_rmse_minutes=("rmse_minutes", "mean"),
        mean_bias_minutes=("bias_minutes", "mean"),
    ).reset_index().to_csv(output / "SOURCE_VALIDATION_RESULTS.csv", index=False)
    final_protocol(output, study, selections)
    figures(output, predictions, distributions, selections, study)
    print(f"Verified both validation sources for {len(summary)} checkpoints and {len(prefix)} Phase 6 prefixes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    summarize(parser.parse_args().output)
