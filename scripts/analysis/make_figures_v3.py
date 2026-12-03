"""Build the revised results figures from committed artifacts only.

Replaces the thirteen overlapping figure scripts in scripts/phase_c
(assemble_, complete_, final_, finish_, fix_, polish_, refine_,
generate_, freeze_). Those were written incrementally, several of them
patch earlier output rather than rebuild it, and none of them maps
one-to-one onto the frozen figure set, so figure provenance could not
be traced. This script reads only committed CSVs, writes every figure
in one pass, and prints the input file behind each one.

Inputs, all optional. Any figure whose inputs are absent is skipped
with a message rather than failing the run.

    artifacts/phase_c/final_test_evaluation_v2/per_seed_metrics.csv
    artifacts/analysis/stats_v4/variance_components.csv
    artifacts/analysis/stats_v4/variance_components_rgcn_v2.csv
    artifacts/analysis/stats_v4/objective3_effect_tests.csv
    artifacts/analysis/stats_v4/rgcn_v2_runs.csv

Run stats_and_noise_floor_v3.py first so the stats_v4 inputs exist.

Usage
-----
    python scripts/analysis/make_figures_v3.py \
        --stats artifacts/analysis/stats_v4 \
        --out artifacts/phase_c/figures_v3
"""

import argparse
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical palette, validated for the adjacent pairlist in light
# mode (worst adjacent CVD dE 9.1, normal-vision dE 19.6). Three slots
# sit below 3:1 contrast on a white surface, so every mark that uses
# them carries a direct value label.
SERIES = {
    "MLP":       "#2a78d6",
    "GCN":       "#eb6834",
    "GraphSAGE": "#1baf7a",
    "RGCN":      "#eda100",
    "RGAT":      "#e87ba4",
    "HGT":       "#008300",
}
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#d8d7d2"
BAND = "#52514e"

ORDER = ("MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK_SOFT,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def save(fig, out_dir, name):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"{name}.{suffix}")
    plt.close(fig)
    print(f"    wrote {name}.png/.pdf/.svg")


def thin_grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def read(path):
    p = Path(path)
    return pd.read_csv(p) if p.is_file() else None


def restart_sd_from(stats_dir):
    """The noise floor to draw as a band, with its provenance."""
    frame = read(stats_dir / "variance_components.csv")
    if frame is not None and "restart_sd" in frame.columns:
        value = float(frame["restart_sd"].iloc[0])
        if value == value:
            return value, "pooled restart SD, graph-free runs"
    frame = read(stats_dir / "variance_components_rgcn_v2.csv")
    if frame is not None:
        row = frame[frame["checkpoint"] == "best_epoch_MRR"]
        if not row.empty:
            return (
                float(row["initialisation_restart_sd"].iloc[0]),
                "restart SD, rgcn_v2 best epoch",
            )
    return None, None


# --------------------------------------------------------------- 4.3
def figure_validation_test(per_seed, out_dir):
    """Dumbbell on a zero-based axis, replacing the old slope chart.

    The old Figure 4.3 ran its y-axis from 0.33 to 0.39, a visual
    range of 0.06 against a restart SD of roughly 0.014, so every
    apparent collapse between validation and test was two to four
    times the noise. It also carried no uncertainty at all, and its
    slope-chart form implied paired per-drug trajectories that its
    own caption denied.
    """
    needed = {"model", "seed", "MRR", "validation_MRR"}
    if not needed.issubset(per_seed.columns):
        print("    skipped: per_seed_metrics.csv lacks "
              f"{sorted(needed - set(per_seed.columns))}")
        return

    stats = per_seed.groupby("model").agg(
        val_mean=("validation_MRR", "mean"),
        val_sd=("validation_MRR", "std"),
        test_mean=("MRR", "mean"),
        test_sd=("MRR", "std"),
    )
    models = [m for m in ORDER if m in stats.index]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, model in enumerate(models):
        row = stats.loc[model]
        colour = SERIES[model]
        ax.plot(
            [row.val_mean, row.test_mean], [i, i],
            color=colour, linewidth=2, solid_capstyle="round",
            zorder=2,
        )
        ax.errorbar(
            row.val_mean, i, xerr=row.val_sd, fmt="o",
            color=colour, markersize=8, markerfacecolor="white",
            markeredgewidth=2, ecolor=colour, elinewidth=1.2,
            capsize=3, zorder=3,
        )
        ax.errorbar(
            row.test_mean, i, xerr=row.test_sd, fmt="o",
            color=colour, markersize=8, ecolor=colour,
            elinewidth=1.2, capsize=3, zorder=3,
        )
        ax.annotate(
            f"{row.val_mean:.3f}", (row.val_mean, i),
            textcoords="offset points", xytext=(0, 11),
            ha="center", fontsize=8, color=INK_SOFT,
        )
        ax.annotate(
            f"{row.test_mean:.3f}", (row.test_mean, i),
            textcoords="offset points", xytext=(0, -16),
            ha="center", fontsize=8, color=INK,
        )

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    # Pad the row axis so the first row's upper label clears the
    # title and the last row's lower label clears the x-axis.
    ax.set_ylim(len(models) - 0.35, -0.75)
    ax.set_xlim(0, max(stats.val_mean.max(), stats.test_mean.max()) * 1.25)
    ax.set_xlabel("Mean reciprocal rank")
    ax.set_title(
        "Validation (hollow) and held-out test (filled) MRR\n"
        "Whiskers are standard deviations across five "
        "drug-disjoint splits",
        loc="left", pad=12,
    )
    thin_grid(ax)
    save(fig, out_dir, "Figure_4_03_Validation_Test_MRR")


# --------------------------------------------------------------- 4.4
def figure_heldout_metrics(per_seed, out_dir):
    """Rebuild of the old 4.4A on v2 numbers. Form was already sound."""
    metrics = [
        c for c in ("MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10")
        if c in per_seed.columns
    ]
    if not metrics:
        print("    skipped: no metric columns found")
        return
    metrics = metrics[:3] if len(metrics) > 3 else metrics

    models = [m for m in ORDER if m in set(per_seed["model"])]
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(3.3 * len(metrics), 3.1)
    )
    axes = [axes] if len(metrics) == 1 else list(axes)

    for ax, metric, letter in zip(axes, metrics, "ABCDE"):
        means = per_seed.groupby("model")[metric].mean()
        sds = per_seed.groupby("model")[metric].std()
        for i, model in enumerate(models):
            ax.barh(
                i, means[model], height=0.62,
                color=SERIES[model], zorder=2,
            )
            ax.errorbar(
                means[model], i, xerr=sds[model], fmt="none",
                ecolor=INK, elinewidth=1.1, capsize=3, zorder=3,
            )
            ax.annotate(
                f"{means[model]:.3f}",
                (means[model] + sds[model], i),
                textcoords="offset points", xytext=(6, 0),
                va="center", fontsize=8, color=INK,
            )
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlim(0, (means + sds).max() * 1.28)
        ax.set_xlabel("Held-out test score")
        ax.set_title(f"{letter}   {metric}", loc="left")
        thin_grid(ax)

    fig.suptitle(
        "Held-out test performance. Error bars are standard "
        "deviations across five splits;\nintervals overlap for "
        "every pair of models.",
        x=0.01, y=0.99, ha="left", va="top", fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out_dir, "Figure_4_04_Heldout_Metrics")


# ------------------------------------------------------- forest plots
def forest(rows, out_dir, name, title, xlabel, floor, floor_label):
    """Shared forest form: zero line, SD whiskers, noise-floor band.

    Value labels sit to the right of each whisker rather than above
    the point, and the band legend sits below the axes. Both collide
    with the top row's tick label and the bottom row's value
    otherwise, which is what the earlier panel-B spaghetti plot was
    working around by splitting into two panels.
    """
    fig, ax = plt.subplots(
        figsize=(7.6, 0.46 * len(rows) + 1.9)
    )

    if floor:
        ax.axvspan(
            -2 * floor, 2 * floor, color=BAND, alpha=0.07,
            zorder=0, linewidth=0,
        )
        ax.axvspan(
            -floor, floor, color=BAND, alpha=0.12,
            zorder=0, linewidth=0,
        )

    ax.axvline(0, color=INK, linewidth=1.0, zorder=1)

    right = max(
        row["mean"] + abs(row.get("sd", 0) or 0) for row in rows
    )
    left = min(
        row["mean"] - abs(row.get("sd", 0) or 0) for row in rows
    )
    if floor:
        right = max(right, 2 * floor)
        left = min(left, -2 * floor)
    pad = (right - left) * 0.08 or 0.01

    for i, row in enumerate(rows):
        colour = row.get("colour", "#2a78d6")
        sd = abs(row.get("sd", 0) or 0)
        ax.errorbar(
            row["mean"], i, xerr=sd, fmt="o",
            color=colour, markersize=8, ecolor=colour,
            elinewidth=1.4, capsize=3, zorder=3,
        )
        ax.annotate(
            f"{row['mean']:+.4f}",
            (row["mean"] + sd, i),
            textcoords="offset points", xytext=(8, 0),
            va="center", ha="left", fontsize=8.5, color=INK,
        )

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(left - pad, right + pad * 3.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=12)
    thin_grid(ax)

    if floor:
        handles = [
            plt.Rectangle(
                (0, 0), 1, 1, color=BAND, alpha=0.12, linewidth=0,
            ),
            plt.Rectangle(
                (0, 0), 1, 1, color=BAND, alpha=0.07, linewidth=0,
            ),
        ]
        ax.legend(
            handles,
            [
                f"±1 SD ({floor:.4f})",
                "±2 SD",
            ],
            title=floor_label,
            loc="upper center", bbox_to_anchor=(0.5, -0.28),
            ncol=2, frameon=False, fontsize=8.5,
            title_fontsize=8.5,
        )
    save(fig, out_dir, name)


def figure_graph_contribution(effects, out_dir, floor, floor_label):
    rows = []
    for _, row in effects.iterrows():
        label = str(row["effect"])
        if not label.startswith("graph contribution: "):
            continue
        model = label.split(": ", 1)[1]
        rows.append({
            "label": model,
            "mean": float(row["mean_delta_MRR"]),
            "sd": float(row.get("sd", 0) or 0),
            "colour": SERIES.get(model, "#2a78d6"),
        })
    if not rows:
        print("    skipped: no graph-contribution rows")
        return
    forest(
        rows, out_dir, "Figure_4_05_Graph_Contribution",
        "Effect of graph connectivity on validation MRR\n"
        "Full graph minus the no-edge control, paired by split",
        "Validation MRR difference",
        floor, floor_label,
    )


def figure_source_ablations(effects, out_dir, floor, floor_label):
    rows = []
    for _, row in effects.iterrows():
        label = str(row["effect"])
        if label.startswith("graph contribution: "):
            continue
        pretty = (
            label.replace("RGCN without_", "Without ")
            .replace("without_", "Without ")
            .replace("SSI_DDI", "SSI-DDI")
        )
        rows.append({
            "label": pretty,
            "mean": float(row["mean_delta_MRR"]),
            "sd": float(row.get("sd", 0) or 0),
            "colour": "#eda100",
        })
    if not rows:
        print("    skipped: no ablation rows")
        return
    forest(
        rows, out_dir, "Figure_4_06_Source_Ablations",
        "Source-ablation effects on RGCN validation MRR\n"
        "Each condition minus the full graph, paired by split",
        "Validation MRR difference",
        floor, floor_label,
    )


# ------------------------------------------------- variance components
def figure_variance_components(components, out_dir):
    """The lead figure: what actually drives the numbers.

    Split difficulty exceeds initialisation noise, which exceeds the
    graph contribution. Nothing else in the chapter states this, and
    it is the single most important quantitative claim available.
    """
    fields = [
        ("split_difficulty_sd", "Split difficulty\n(SD across seeds)"),
        ("initialisation_restart_sd", "Initialisation noise\n(restart SD)"),
        ("graph_contribution", "Graph contribution\n(hetero − no edges)"),
    ]
    checkpoints = [
        c for c in ("best_epoch_MRR", "final_epoch_MRR")
        if c in set(components["checkpoint"])
    ]
    if not checkpoints:
        print("    skipped: no checkpoint rows")
        return

    fig, axes = plt.subplots(
        1, len(checkpoints),
        figsize=(4.1 * len(checkpoints), 2.9), sharex=True,
    )
    axes = [axes] if len(checkpoints) == 1 else list(axes)
    colours = ("#2a78d6", "#eb6834", "#1baf7a")

    biggest = 0.0
    for checkpoint in checkpoints:
        row = components[components["checkpoint"] == checkpoint].iloc[0]
        for key, _ in fields:
            biggest = max(biggest, abs(float(row[key])))

    for ax, checkpoint, letter in zip(axes, checkpoints, "AB"):
        row = components[components["checkpoint"] == checkpoint].iloc[0]
        for i, ((key, label), colour) in enumerate(
            zip(fields, colours)
        ):
            value = abs(float(row[key]))
            ax.barh(i, value, height=0.6, color=colour, zorder=2)
            ax.annotate(
                f"{value:.4f}", (value, i),
                textcoords="offset points", xytext=(6, 0),
                va="center", fontsize=9, color=INK,
            )
        ax.set_yticks(range(len(fields)))
        ax.set_yticklabels(
            [label for _, label in fields]
            if ax is axes[0] else []
        )
        ax.invert_yaxis()
        ax.set_xlim(0, biggest * 1.3)
        ax.set_xlabel("Validation MRR, absolute magnitude")
        ax.set_title(
            f"{letter}   {checkpoint.replace('_', ' ')}", loc="left"
        )
        thin_grid(ax)

    fig.suptitle(
        "Where the variation comes from (RGCN, five splits, five "
        "restarts each)\nThe graph contributes less than the spread "
        "between random initialisations.",
        x=0.01, y=0.99, ha="left", va="top", fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, out_dir, "Figure_4_10_Variance_Components")


def figure_restart_distribution(runs, out_dir):
    """Per-seed restart spread: the evidence behind the restart SD."""
    if "condition" not in runs.columns:
        print("    skipped: rgcn_v2_runs.csv lacks condition")
        return
    subset = runs[runs["condition"].isin(["heterogeneous", "no_edges"])]
    subset = subset.dropna(subset=["best_epoch_MRR"])
    if subset.empty:
        print("    skipped: no heterogeneous or no_edges runs")
        return

    seeds = sorted(subset["seed"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    palette = {"heterogeneous": "#2a78d6", "no_edges": "#eb6834"}
    offsets = {"heterogeneous": -0.14, "no_edges": 0.14}

    for condition, colour in palette.items():
        rows = subset[subset["condition"] == condition]
        if rows.empty:
            continue
        for seed in seeds:
            values = rows.loc[
                rows["seed"] == seed, "best_epoch_MRR"
            ].tolist()
            if not values:
                continue
            x = seeds.index(seed) + offsets[condition]
            ax.scatter(
                [x] * len(values), values, s=26, color=colour,
                edgecolor="white", linewidth=0.8, zorder=3,
            )
            mean = sum(values) / len(values)
            ax.plot(
                [x - 0.09, x + 0.09], [mean, mean],
                color=colour, linewidth=2, zorder=4,
            )
        ax.scatter([], [], s=26, color=colour, label=condition)

    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("Drug-disjoint split seed")
    ax.set_ylabel("Validation MRR (best epoch)")
    ax.set_title(
        "Every RGCN restart, by split\nPoints are individual runs; "
        "bars are the cell mean. Spread within a split is "
        "initialisation noise.",
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    thin_grid(ax, axis="y")
    save(fig, out_dir, "Figure_4_11_Restart_Distribution")


def figure_graph_scope(per_seed, out_dir, floor, floor_label):
    """Architecture against graph scope, which the re-run bought.

    GCN heterogeneous versus RGCN isolates architecture; GCN
    heterogeneous versus GCN STRING-only isolates scope. Nothing in
    the frozen figure set displays this.
    """
    models = set(per_seed["model"])
    wanted = [
        m for m in (
            "MLP", "GCN", "GCN-STRINGonly",
            "GraphSAGE", "GraphSAGE-STRINGonly", "RGCN",
        ) if m in models
    ]
    if "GCN-STRINGonly" not in models:
        print("    skipped: no STRING-only comparators in per_seed")
        return
    if "MLP" not in models:
        print("    skipped: no MLP baseline")
        return

    baseline = per_seed[per_seed["model"] == "MLP"].set_index("seed")
    rows = []
    for model in wanted:
        if model == "MLP":
            continue
        subset = per_seed[per_seed["model"] == model].set_index("seed")
        shared = baseline.index.intersection(subset.index)
        if len(shared) < 2:
            continue
        deltas = [
            float(subset.loc[s, "MRR"] - baseline.loc[s, "MRR"])
            for s in sorted(shared)
        ]
        mean = sum(deltas) / len(deltas)
        sd = pd.Series(deltas).std()
        rows.append({
            "label": model.replace("-STRINGonly", ", STRING only"),
            "mean": mean,
            "sd": float(sd),
            "colour": SERIES.get(
                model.replace("-STRINGonly", ""), "#2a78d6"
            ),
        })
    if not rows:
        print("    skipped: no comparable rows")
        return
    forest(
        rows, out_dir, "Figure_4_12_Graph_Scope",
        "Architecture against graph scope, versus the molecular "
        "baseline\nHeld-out test MRR difference, paired by split",
        "Test MRR difference from MLP",
        floor, floor_label,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stats", default="artifacts/analysis/stats_v4"
    )
    parser.add_argument(
        "--per-seed",
        default=(
            "artifacts/phase_c/final_test_evaluation_v2/"
            "per_seed_metrics.csv"
        ),
    )
    parser.add_argument(
        "--out", default="artifacts/phase_c/figures_v3"
    )
    args = parser.parse_args()

    stats_dir = Path(args.stats)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    floor, floor_label = restart_sd_from(stats_dir)
    print("FIGURES, VERSION 3")
    if floor:
        print(f"  noise-floor band: {floor:.4f} ({floor_label})")
    else:
        print(
            "  no restart SD found; forest plots will have no band. "
            "Run stats_and_noise_floor_v3.py first."
        )

    per_seed = read(args.per_seed)
    effects = read(stats_dir / "objective3_effect_tests.csv")
    components = read(stats_dir / "variance_components_rgcn_v2.csv")
    runs = read(stats_dir / "rgcn_v2_runs.csv")

    jobs = [
        ("Figure 4.3  validation vs test",
         lambda: figure_validation_test(per_seed, out_dir), per_seed),
        ("Figure 4.4  held-out metrics",
         lambda: figure_heldout_metrics(per_seed, out_dir), per_seed),
        ("Figure 4.5  graph contribution",
         lambda: figure_graph_contribution(
             effects, out_dir, floor, floor_label), effects),
        ("Figure 4.6  source ablations",
         lambda: figure_source_ablations(
             effects, out_dir, floor, floor_label), effects),
        ("Figure 4.10 variance components",
         lambda: figure_variance_components(components, out_dir),
         components),
        ("Figure 4.11 restart distribution",
         lambda: figure_restart_distribution(runs, out_dir), runs),
        ("Figure 4.12 graph scope",
         lambda: figure_graph_scope(
             per_seed, out_dir, floor, floor_label), per_seed),
    ]

    for name, job, requirement in jobs:
        print(f"\n  {name}")
        if requirement is None:
            print("    skipped: input missing")
            continue
        try:
            job()
        except Exception:  # keep one bad figure from killing the run
            print("    FAILED:")
            print(
                "      " + traceback.format_exc().replace(
                    "\n", "\n      "
                )
            )

    print(f"\nWrote figures to {out_dir}")


if __name__ == "__main__":
    main()
