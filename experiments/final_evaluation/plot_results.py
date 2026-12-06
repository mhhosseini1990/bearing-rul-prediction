"""Publication figures from the saved Phase 9 evaluation tables."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

MODELS = ("lstm", "gru")
BENCHMARK = "lifetime_baseline"
METHODS = (*MODELS, BENCHMARK)
PALETTE = {"lstm": "#21618C", "gru": "#A84A2B", BENCHMARK: "#60666D"}
LABELS = {"lstm": "LSTM", "gru": "GRU", BENCHMARK: "Lifetime benchmark"}
MARKERS = {"lstm": "o", "gru": "s", BENCHMARK: "^"}
SEED_STYLES = {42: "-", 123: "--", 2026: "-."}
SOURCES = ("XJTU-SY", "PRONOSTIA")
MAE = ("macro_mae_minutes", "MAE (min)")
RMSE = ("macro_rmse_minutes", "Mean per-bearing RMSE (min)")


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_bars(folder, name, title, frame, group_order, group_labels, methods, left=MAE, right=RMSE, *, signed=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = np.arange(len(group_order))
    width = 0.72 / len(methods)
    for ax, (field, label) in zip(axes, (left, right)):
        for i, method in enumerate(methods):
            part = frame.loc[frame.model.eq(method)].set_index("group").reindex(group_order)
            center = x + (i - (len(methods) - 1) / 2) * width
            bars = ax.bar(center, part[field], width * 0.90, color=PALETTE[method], label=LABELS[method])
            if len(group_order) <= 2:
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set_xticks(x, group_labels)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.22)
        if signed and field.endswith("bias_minutes"):
            ax.axhline(0, color="#242424", lw=0.8)
            ax.margins(y=0.18)
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.17)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(methods), frameon=False)
    fig.suptitle(title)
    save(fig, folder, name)


def overall_plot(folder, overall):
    complete = overall.loc[overall.seed_scope.eq("three_seed_mean")].set_index("model")
    single = overall.loc[overall.seed_scope.eq("single_seed")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4), layout="constrained")
    for ax, (column, label) in zip(axes, (MAE, RMSE)):
        for i, model in enumerate(MODELS):
            value = complete.loc[model, column]
            ax.bar(i, value, width=0.58, color=PALETTE[model], alpha=0.84)
            part = single.loc[single.model.eq(model)].sort_values("seed")
            ax.scatter(i + np.linspace(-0.15, 0.15, len(part)), part[column], marker=MARKERS[model],
                       facecolors="white", edgecolors="#232323", linewidths=0.9, s=28, zorder=3)
            ax.annotate(f"{value:.1f}", (i, max(value, part[column].max())), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom")
        ax.set_xticks([0, 1], [LABELS[model] for model in MODELS])
        ax.set(ylabel=label, ylim=(0, max(complete[column].max(), single[column].max()) * 1.2))
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Outer-test error · 21 equally weighted bearings\nBars show three-seed means; points show individual seeds")
    save(fig, folder, "overall_mae_rmse")


def bearing_label(value):
    source, name = value.split(":")
    return f"{'P' if source == 'PRONOSTIA' else 'X'} {name.removeprefix('Bearing')}"


def bearing_plot(folder, per_bearing, field, title, xlabel, filename, *, signed=False):
    frame = per_bearing.groupby(["bearing_id", "model"])[field].mean().unstack()
    y = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(8, 8.6), layout="constrained")
    for i, (_, row) in enumerate(frame.iterrows()):
        ax.plot([row.lstm, row.gru], [i, i], color="#ACADB0", lw=0.75, zorder=1)
    for model in MODELS:
        ax.scatter(frame[model], y, color=PALETTE[model], marker=MARKERS[model], s=32, label=LABELS[model], zorder=2)
    if signed:
        ax.axvline(0, color="#303030", lw=0.85)
    else:
        ax.set_xlim(left=0)
    source_count = sum(bearing.startswith("PRONOSTIA:") for bearing in frame.index)
    ax.axhline(source_count - 0.5, color="#7C8087", ls=":", lw=0.8)
    ax.set_yticks(y, [bearing_label(bearing) for bearing in frame.index])
    ax.invert_yaxis()
    ax.set(title=title + "\nP = PRONOSTIA, X = XJTU-SY", xlabel=xlabel)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", frameon=False)
    save(fig, folder, filename)


def error_distributions(folder, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, source in zip(axes, SOURCES):
        for model in MODELS:
            part = predictions.loc[predictions.model.eq(model) & predictions.dataset_source.eq(source)]
            err = (part.predicted_rul_minutes - part.rul_minutes).to_numpy()
            counts = part.groupby(["bearing_id", "seed"]).rul_minutes.transform("size").to_numpy()
            weight = 1 / counts
            order = np.argsort(err, kind="stable")
            ax.step(err[order], np.cumsum(weight[order]) / weight.sum(), where="post", c=PALETTE[model],
                    ls="-" if model == "lstm" else "--", label=LABELS[model])
        ax.axvline(0, c="#444444", ls=":", lw=1)
        ax.set(title=source, xlabel="Predicted minus actual RUL (min)", ylim=(0, 1.01))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Cumulative fraction")
    axes[1].legend(frameon=False)
    fig.suptitle("Signed error distributions · Equal weight per bearing and seed")
    save(fig, folder, "prediction_error_distributions")


def seed_plot(folder, overall):
    single = overall.loc[overall.seed_scope.eq("single_seed")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, (field, label) in zip(axes, (MAE, RMSE)):
        for model in MODELS:
            part = single.loc[single.model.eq(model)].sort_values("seed")
            ax.plot(part.seed.astype(int).astype(str), part[field], c=PALETTE[model], marker=MARKERS[model],
                    ls="-" if model == "lstm" else "--", label=LABELS[model])
        ax.set(xlabel="Training seed", ylabel=label, ylim=(0, None))
        ax.grid(alpha=0.2)
    axes[1].legend(frameon=False)
    fig.suptitle("Outer-test seed variability · Equal-bearing metrics")
    save(fig, folder, "seed_variability")


def trajectories(folder, neural, benchmark):
    destination = folder / "bearing_trajectories"
    destination.mkdir(exist_ok=True)
    handles = [
        Line2D([0], [0], color="#252525", label="Actual RUL"),
        Line2D([0], [0], color=PALETTE[BENCHMARK], ls=":", label="Lifetime benchmark"),
        *[Line2D([0], [0], color="#3F4D59", ls=style, label=f"Model seed {seed}")
          for seed, style in SEED_STYLES.items()],
    ]
    with PdfPages(folder / "all_outer_bearing_trajectories.pdf") as bundle:
        for (fold, bearing), observed in benchmark.groupby(["fold", "bearing_id"], sort=True):
            network = neural.loc[neural.fold.eq(fold)]
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharex=True, sharey=True, layout="constrained")
            age = observed.elapsed_seconds / 60
            for ax, name in zip(axes, MODELS):
                ax.plot(age, observed.rul_minutes, color="#252525", lw=1.5)
                ax.plot(age, observed.predicted_rul_minutes, color=PALETTE[BENCHMARK], lw=1.1, ls=":")
                for seed, part in network.loc[network.model.eq(name)].groupby("seed", sort=True):
                    ax.plot(part.elapsed_seconds / 60, part.predicted_rul_minutes, color=PALETTE[name],
                            lw=1.0, ls=SEED_STYLES[seed], alpha=0.9)
                ax.set(title=LABELS[name], xlabel="Elapsed operating age (min)")
                ax.grid(alpha=0.2)
            ymax = max(observed.rul_minutes.max(), observed.predicted_rul_minutes.max(),
                       network.predicted_rul_minutes.max())
            axes[0].set_ylim(0, ymax * 1.06)
            axes[0].set_ylabel("Remaining useful life (min)")
            fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
            fig.suptitle(f"{bearing} · {observed.condition.iloc[0]} · {fold}")
            bundle.savefig(fig, bbox_inches="tight")
            fig.savefig(destination / f"{fold}_{bearing.replace(':', '_')}.png", dpi=190,
                        bbox_inches="tight", facecolor="white")
            plt.close(fig)


def make_figures(output, predictions, benchmark, overall, dataset, per_bearing, late, bench, historical):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "axes.axisbelow": True,
    })
    overall_plot(folder, overall)
    bearing_plot(folder, per_bearing, "mae_minutes", "Per-bearing MAE · Three-seed mean",
                 "MAE (min)", "per_bearing_mae")
    bearing_plot(folder, per_bearing, "prediction_bias_minutes", "Per-bearing signed bias · Three-seed mean",
                 "Predicted minus actual RUL (min)", "signed_prediction_bias", signed=True)
    dataset_means = dataset.loc[dataset.seed_scope.eq("three_seed_mean")].assign(group=lambda data: data.dataset_source)
    plot_bars(folder, "dataset_comparison", "Outer-test error by dataset · Equal-bearing means",
              dataset_means, SOURCES, SOURCES, MODELS)
    error_distributions(folder, predictions)
    seed_plot(folder, overall)
    ranges = late.loc[late.scope.eq("all") & late.seed.isna()].assign(group=lambda data: data.rul_range)
    order = ("rul_le_30", "rul_le_60", "rul_le_120", "rul_gt_500")
    support = ranges.loc[ranges.model.eq(BENCHMARK)].set_index("group")
    labels = [
        f"{label}\n{int(support.loc[group, 'eligible_bearings'])} bearings"
        for label, group in zip(("≤30", "≤60", "≤120", ">500"), order)
    ]
    plot_bars(folder, "performance_by_rul_range", "Error by actual RUL range (min) · Overlapping late-life cutoffs",
              ranges, order, labels, METHODS, MAE, ("macro_bias_minutes", "Signed bias (min)"), signed=True)
    with_benchmark = pd.concat([
        dataset_means, bench.loc[bench.scope.eq("dataset")].assign(group=lambda frame: frame.dataset_source),
        overall.loc[overall.seed_scope.eq("three_seed_mean")].assign(group="All bearings"),
        bench.loc[bench.scope.eq("all")].assign(group="All bearings"),
    ], ignore_index=True)
    plot_bars(folder, "neural_vs_lifetime_benchmark", "Neural architectures and the train-only lifetime benchmark",
              with_benchmark, ("All bearings", *SOURCES), ("All bearings", *SOURCES), METHODS)
    old = historical.loc[historical.scope.eq("matched_xjtu") & historical.seed.isna()]
    if not old.empty:
        matched = pd.concat([
            old.assign(group="Historical", macro_mae_minutes=old.historical_macro_mae_minutes,
                       macro_rmse_minutes=old.historical_macro_rmse_minutes),
            old.assign(group="Integrated", macro_mae_minutes=old.current_macro_mae_minutes,
                       macro_rmse_minutes=old.current_macro_rmse_minutes),
        ], ignore_index=True)
        plot_bars(folder, "historical_comparison", "Historical protocol comparison · Matched XJTU-SY observations",
                  matched, ("Historical", "Integrated"), ("Historical", "Integrated"), MODELS)
    trajectories(folder, predictions, benchmark)
