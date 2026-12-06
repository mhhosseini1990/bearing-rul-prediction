"""Screen one-factor changes, then confirm the best preset per architecture."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.optimization.compare_datasets import MODELS, OUTPUT, Pilots

METRIC = "validation_macro_mae_minutes"
_PILOTS = None


def worker_fit(task):
    global _PILOTS
    if _PILOTS is None:
        _PILOTS = Pilots()
    return _PILOTS.fit(*task)


class Search:
    def __init__(self, pilots, output, treatment, executor):
        self.pilots = pilots
        self.output = output
        self.treatment = treatment
        self.executor = executor
        self.reference = pilots.reference
        self.budget = pilots.budget(matched=False)
        self.minute = pilots.settings["maximum_screening_sequence_length"] - 1
        self.seed = pilots.settings["seeds"][0]
        self.rows = []
        self.comparisons = []
        self.candidates = {}
        self.anchor = {}

    def measure(self, candidates, seeds, stage):
        tasks = []
        for model, candidate, preset in candidates:
            if (model, candidate) in self.candidates and self.candidates[model, candidate] != preset:
                raise ValueError(f"Preset {candidate} changed during the search")
            self.candidates[model, candidate] = preset
            for fold in self.pilots.folds:
                for seed in seeds:
                    identity = {
                        "candidate": candidate, "fold": fold, "treatment": self.treatment, "model": model,
                    }
                    tasks.append((self.output / "runs", identity, dict(preset, seed=seed), self.budget, self.minute))
                    target = self.pilots.prepared(fold, self.treatment, preset["sequence_length"], self.minute)[1]
                    timestamp = target.trace[["bearing_id", "elapsed_seconds", "rul_minutes"]]
                    if fold in self.anchor:
                        pd.testing.assert_frame_equal(timestamp, self.anchor[fold])
                    else:
                        self.anchor[fold] = timestamp
        results = list(self.executor.map(worker_fit, tasks))
        self.rows.extend(dict(row, stage=stage) for row in results)
        pd.DataFrame(self.rows).to_csv(self.output / "HYPERPARAMETER_SEARCH_RESULTS.csv", index=False)
        return results

    def best(self, candidates, stage):
        eligible = set((model, name) for model, name, _ in candidates)
        screen = pd.DataFrame([
            row for row in self.rows
            if row["seed"] == self.seed and (row["model"], row["candidate"]) in eligible
        ]).drop_duplicates(["model", "candidate", "fold", "seed"], keep="first")
        rank = screen.groupby(["model", "candidate"], as_index=False).agg(
            mean_val_mae=(METRIC, "mean"), folds=("fold", "nunique"),
        )
        if not rank.folds.eq(len(self.pilots.folds)).all() or len(rank) != len(eligible):
            raise RuntimeError(f"Incomplete screen for {stage}")
        # Candidate order gives the incumbent priority on exact ties.
        rank["order"] = rank.apply(lambda row: list(self.candidates).index((row.model, row.candidate)), axis=1)
        rank = rank.sort_values(["model", "mean_val_mae", "order"])
        self.comparisons.extend(rank.drop(columns="order").assign(stage=stage).to_dict("records"))
        pd.DataFrame(self.comparisons).to_csv(self.output / "SCREENING_STAGE_RANKINGS.csv", index=False)
        return [(row.model, row.candidate, self.candidates[row.model, row.candidate])
                for row in rank.drop_duplicates("model").itertuples()]

    def learning(self):
        anchor = [(model, "reference", self.reference) for model in MODELS]
        measured = [
            (model, name, dict(self.reference, **change))
            for model in MODELS
            for name, change in (
                ("A_lr_0p0003", {"learning_rate": 0.0003}),
                ("A_batch_64", {"batch_size": 64}),
                ("A_batch_32", {"batch_size": 32}),
            )
        ]
        self.measure(anchor + measured, [self.seed], "A_learning")
        top = self.best(anchor + measured, "A_fixed_learning_rate")
        scheduled = [
            (model, "A_plateau", dict(preset, scheduler=self.pilots.settings["plateau_scheduler"]))
            for model, _, preset in top
        ]
        self.measure(scheduled, [self.seed], "A_learning")
        return self.best(anchor + measured + scheduled, "A_learning"), anchor

    def capacity(self, parents):
        measured = [
            (model, name, dict(preset, **change))
            for model, _, preset in parents
            for name, change in (
                ("B_hidden_16", {"hidden_size": 16}),
                ("B_hidden_64", {"hidden_size": 64}),
                ("B_length_10", {"sequence_length": 10}),
                ("B_length_30", {"sequence_length": 30}),
            )
        ]
        self.measure(measured, [self.seed], "B_capacity_history")
        return self.best(parents + measured, "B_capacity_history")

    def loss_and_output(self, parents):
        diagnostic = pd.read_csv(self.output / "longest_bearing" / "CHECKPOINT_DIAGNOSTICS.csv")
        if not (
            diagnostic.val_fraction_in_linear_region.eq(0).all()
            and diagnostic.softplus_derivative_max.lt(0.5).all()
        ):
            raise ValueError("Phase 5 residual and output diagnostics do not support the planned ablations")
        measured = [
            (model, name, dict(preset, **change))
            for model, _, preset in parents
            for name, change in (
                ("C_beta_0p1", {"beta": 0.1}),
                ("C_linear", {"output_activation": "linear"}),
            )
        ]
        self.measure(measured, [self.seed], "C_loss_output")
        return self.best(parents + measured, "C_loss_output")

    def confirm(self, finalists, reference):
        comparison = {(model, name): preset for model, name, preset in reference + finalists}
        other_seeds = [seed for seed in self.pilots.settings["seeds"] if seed != self.seed]
        self.measure([(model, name, preset) for (model, name), preset in comparison.items()],
                     other_seeds, "confirmation")
        subsets = pd.DataFrame([
            row for row in self.rows if (row["model"], row["candidate"]) in comparison
        ]).drop_duplicates(["model", "candidate", "fold", "seed"], keep="first")
        subsets.to_csv(self.output / "FINALIST_RESULTS.csv", index=False)
        long_fold = max(self.anchor, key=lambda fold: len(self.anchor[fold]))
        recommendations = []
        pair_rows = []
        key = ["fold", "seed"]
        for model, finalist, _ in finalists:
            control = subsets.loc[(subsets.model == model) & (subsets.candidate == "reference")].set_index(key)
            treatment = subsets.loc[(subsets.model == model) & (subsets.candidate == finalist)].set_index(key)
            if len(control) != len(self.pilots.settings["seeds"]) * len(self.pilots.folds):
                raise RuntimeError(f"Missing confirmation runs for {model}")
            pair = control[[METRIC]].rename(columns={METRIC: "reference_mae_minutes"}).join(
                treatment[[METRIC]].rename(columns={METRIC: "finalist_mae_minutes"}), validate="one_to_one",
            )
            if not np.isfinite(pair.to_numpy()).all():
                raise RuntimeError(f"Unpaired finalist confirmation for {model}")
            pair["delta_mae_minutes"] = pair.finalist_mae_minutes - pair.reference_mae_minutes
            mean = float(pair.delta_mae_minutes.mean())
            long_mean = float(pair.loc[long_fold].delta_mae_minutes.mean())
            holdout_seeds_mean = float(pair.loc[pair.index.get_level_values("seed") != self.seed].delta_mae_minutes.mean())
            improved = mean < 0 and holdout_seeds_mean < 0 and long_mean <= 0
            selected = finalist if improved else "reference"
            recommendations.append({
                "model": model, "treatment": self.treatment, "candidate": selected, "screening_finalist": finalist,
                "finalist_mean_mae_delta_minutes": mean, "finalist_long_bearing_mae_delta_minutes": long_mean,
                "finalist_new_seeds_mae_delta_minutes": holdout_seeds_mean, "validated_improvement": improved,
                "settings": {key: value for key, value in comparison[model, selected].items() if key != "seed"},
            })
            pair_rows.append(pair.reset_index().assign(model=model, finalist=finalist))
        pd.concat(pair_rows, ignore_index=True).to_csv(self.output / "FINALIST_PAIRED_COMPARISON.csv", index=False)
        return recommendations


def run(output, treatment, workers, through):
    pilots = Pilots()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        search = Search(pilots, output, treatment, executor)
        best, reference = search.learning()
        if through == "A":
            return
        best = search.capacity(best)
        if through == "B":
            return
        best = search.loss_and_output(best)
        if through == "C":
            return
        recommendations = search.confirm(best, reference)
        training_keys = (
            "sequence_length", "hidden_size", "num_layers", "output_activation", "optimizer",
            "learning_rate", "weight_decay", "batch_size", "loss", "beta", "gradient_clip",
            "scheduler", "cpu_threads",
        )
        for result in recommendations:
            result["settings"] = {key: result["settings"][key] for key in training_keys}
            result["settings"]["training_sampler"] = "equal bearing probability, with replacement in full batches"
        (output / "RECOMMENDED_CONFIGURATIONS.json").write_text(json.dumps({
            "recommendation_rule": "Improve average MAE overall and on the two confirmation seeds, "
                                   "with no mean MAE increase on the longest validation bearing",
            "budget": search.budget, "minimum_scoring_minute": search.minute,
            "recommendations": recommendations,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--treatment", choices=("B", "C"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--through", choices=("A", "B", "C", "confirmation"), default="confirmation")
    args = parser.parse_args()
    run(args.output, args.treatment, args.workers, args.through)
