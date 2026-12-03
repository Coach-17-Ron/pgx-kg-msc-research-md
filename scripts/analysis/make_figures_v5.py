"""Final results figures. Factual titles only; no interpretation.

Version 5 derives the case-rank path from --popularity rather than
hardcoding the v2 directory, and prefers a resolved gene symbol in the
Objective 4 labels when the popularity output carries one.

Differences from version 3
--------------------------
*   Every title now states only what is plotted. Version 3 carried
    interpretive second lines ("the graph contributes less than the
    spread between random initialisations", "intervals overlap for
    every pair of models"). A figure should not argue; the body text
    argues and the caption records the method. Method notes moved to
    CAPTION_GUIDE_v4.md, which this script writes.
*   The gene-popularity baseline appears in both performance figures.
    Without it a reader cannot tell how much of a 0.34 MRR is the drug
    and how much is that some candidate genes are positive for many
    drugs.
*   New Objective 4 figure: popularity rank of the audited case
    studies against the candidate distribution.
*   New supplementary figure: directed edge counts by relation as a
    sorted bar chart, replacing the seed-by-relation heatmap whose
    columns did not vary.
*   Renumbered to the final eight-figure main set.

Inputs, all optional; a figure whose inputs are absent is skipped.

    artifacts/phase_c/final_test_evaluation_v2/per_seed_metrics.csv
    artifacts/baselines/gene_popularity_v2/per_seed_metrics.csv
    artifacts/analysis/stats_v4/*.csv
    artifacts/phase_c/dissertation_results_FROZEN_v2/
        04_Supplementary_Tables/O1_Relation_Source_Inventory.csv

Usage
-----
    python scripts/baselines/gene_popularity_v2.py \
        --out artifacts/baselines/gene_popularity_v2
    python scripts/analysis/stats_and_noise_floor_v3.py \
        --out artifacts/analysis/stats_v4
    python scripts/analysis/make_figures_v4.py \
        --out artifacts/phase_c/figures_v4
"""

import argparse
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = {
    "Gene popularity": "#52514e",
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

ORDER = (
    "Gene popularity", "MLP", "GCN", "GraphSAGE",
    "RGCN", "RGAT", "HGT",
)
FROZEN = Path(
    "artifacts/phase_c/dissertation_results_FROZEN_v2/"
    "04_Supplementary_Tables"
)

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


def with_popularity(per_seed, popularity):
    """Append the popularity baseline as another model row."""
    if popularity is None or per_seed is None:
        return per_seed
    test = popularity[popularity["partition"] == "test"].copy()
    val = popularity[popularity["partition"] == "validation"]
    if test.empty:
        return per_seed
    test = test.rename(columns={"MRR": "MRR"})
    test["model"] = "Gene popularity"
    if not val.empty:
        lookup = val.set_index("seed")["MRR"]
        test["validation_MRR"] = test["seed"].map(lookup)
    keep = [
        c for c in per_seed.columns
        if c in test.columns or c in ("model",)
    ]
    return pd.concat(
        [per_seed, test[keep]], ignore_index=True, sort=False
    )


def restart_sd_from(stats_dir):
    frame = read(stats_dir / "variance_components.csv")
    if frame is not None and "restart_sd" in frame.columns:
        value = float(frame["restart_sd"].iloc[0])
        if value == value:
            return value, "restart SD"
    frame = read(stats_dir / "variance_components_rgcn_v2.csv")
    if frame is not None:
        row = frame[frame["checkpoint"] == "best_epoch_MRR"]
        if not row.empty:
            return (
                float(row["initialisation_restart_sd"].iloc[0]),
                "restart SD",
            )
    return None, None


# ---------------------------------------------------------- Fig 4.2
def figure_heldout_metrics(per_seed, out_dir):
    metrics = [
        c for c in ("MRR", "Hits@1", "Hits@5")
        if c in per_seed.columns
    ]
    if not metrics:
        print("    skipped: no metric columns")
        return
    models = [m for m in ORDER if m in set(per_seed["model"])]

    fig, axes = plt.subplots(
        1, len(metrics), figsize=(3.4 * len(metrics), 3.3)
    )
    axes = [axes] if len(metrics) == 1 else list(axes)

    for ax, metric, letter in zip(axes, metrics, "ABC"):
        means = per_seed.groupby("model")[metric].mean()
        sds = per_seed.groupby("model")[metric].std()
        for i, model in enumerate(models):
            ax.barh(
                i, means[model], height=0.62,
                color=SERIES.get(model, "#2a78d6"), zorder=2,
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
        ax.set_xlim(0, (means + sds).max() * 1.30)
        ax.set_xlabel(f"Held-out test {metric}")
        ax.set_title(f"{letter}   {metric}", loc="left")
        thin_grid(ax)

    fig.suptitle(
        "Held-out test performance across five drug-disjoint splits",
        x=0.01, y=1.0, ha="left", va="top",
        fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "Figure_4_02_Heldout_Performance")


# ---------------------------------------------------------- Fig 4.3
def figure_validation_test(per_seed, out_dir):
    needed = {"model", "MRR", "validation_MRR"}
    if not needed.issubset(per_seed.columns):
        print(f"    skipped: missing {sorted(needed - set(per_seed.columns))}")
        return
    frame = per_seed.dropna(subset=["validation_MRR"])
    stats = frame.groupby("model").agg(
        val_mean=("validation_MRR", "mean"),
        val_sd=("validation_MRR", "std"),
        test_mean=("MRR", "mean"),
        test_sd=("MRR", "std"),
    )
    models = [m for m in ORDER if m in stats.index]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, model in enumerate(models):
        row = stats.loc[model]
        colour = SERIES.get(model, "#2a78d6")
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

    ax.scatter(
        [], [], s=64, facecolor="white", edgecolor=INK_SOFT,
        linewidth=2, label="Validation",
    )
    ax.scatter([], [], s=64, color=INK_SOFT, label="Held-out test")

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_ylim(len(models) - 0.35, -0.75)
    ax.set_xlim(0, max(stats.val_mean.max(), stats.test_mean.max()) * 1.25)
    ax.set_xlabel("Mean reciprocal rank")
    ax.set_title(
        "Validation and held-out test MRR", loc="left", pad=12,
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    thin_grid(ax)
    save(fig, out_dir, "Figure_4_03_Validation_Test_MRR")


# -------------------------------------------------- forest (4.4-4.7)
def forest(rows, out_dir, name, title, xlabel, floor, floor_label):
    fig, ax = plt.subplots(figsize=(7.6, 0.46 * len(rows) + 1.9))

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

    right = max(r["mean"] + abs(r.get("sd", 0) or 0) for r in rows)
    left = min(r["mean"] - abs(r.get("sd", 0) or 0) for r in rows)
    if floor:
        right, left = max(right, 2 * floor), min(left, -2 * floor)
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
            f"{row['mean']:+.4f}", (row["mean"] + sd, i),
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
            plt.Rectangle((0, 0), 1, 1, color=BAND, alpha=0.12,
                          linewidth=0),
            plt.Rectangle((0, 0), 1, 1, color=BAND, alpha=0.07,
                          linewidth=0),
        ]
        ax.legend(
            handles,
            [f"±1 {floor_label} ({floor:.4f})",
             f"±2 {floor_label}"],
            loc="upper center", bbox_to_anchor=(0.5, -0.28),
            ncol=2, frameon=False, fontsize=8.5,
        )
    save(fig, out_dir, name)


def figure_graph_contribution(effects, out_dir, floor, label):
    rows = []
    for _, row in effects.iterrows():
        name = str(row["effect"])
        if not name.startswith("graph contribution: "):
            continue
        model = name.split(": ", 1)[1]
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
        rows, out_dir, "Figure_4_04_Graph_Contribution",
        "Graph contribution to validation MRR",
        "Validation MRR, full graph minus no-edge control",
        floor, label,
    )


def figure_source_ablations(effects, out_dir, floor, label):
    rows = []
    for _, row in effects.iterrows():
        name = str(row["effect"])
        if name.startswith("graph contribution: "):
            continue
        pretty = (
            name.replace("RGCN without_", "Without ")
            .replace("without_", "Without ")
            .replace("SSI_DDI", "SSI-DDI")
        )
        rows.append({
            "label": pretty,
            "mean": float(row["mean_delta_MRR"]),
            "sd": float(row.get("sd", 0) or 0),
            "colour": SERIES["RGCN"],
        })
    if not rows:
        print("    skipped: no ablation rows")
        return
    forest(
        rows, out_dir, "Figure_4_05_Source_Ablations",
        "Source-ablation effects on RGCN validation MRR",
        "Validation MRR, condition minus full graph",
        floor, label,
    )


def figure_graph_scope(per_seed, out_dir, floor, label):
    models = set(per_seed["model"])
    if "GCN-STRINGonly" not in models or "MLP" not in models:
        print("    skipped: no STRING-only comparators or no MLP")
        return
    baseline = per_seed[per_seed["model"] == "MLP"].set_index("seed")
    rows = []
    for model in (
        "GCN", "GCN-STRINGonly", "GraphSAGE",
        "GraphSAGE-STRINGonly", "RGCN",
    ):
        if model not in models:
            continue
        subset = per_seed[per_seed["model"] == model].set_index("seed")
        shared = baseline.index.intersection(subset.index)
        if len(shared) < 2:
            continue
        deltas = [
            float(subset.loc[s, "MRR"] - baseline.loc[s, "MRR"])
            for s in sorted(shared)
        ]
        rows.append({
            "label": model.replace(
                "-STRINGonly", ", STRING only"
            ),
            "mean": sum(deltas) / len(deltas),
            "sd": float(pd.Series(deltas).std()),
            "colour": SERIES.get(
                model.replace("-STRINGonly", ""), "#2a78d6"
            ),
        })
    if not rows:
        print("    skipped: no comparable rows")
        return
    forest(
        rows, out_dir, "Figure_4_07_Graph_Scope",
        "Architecture and graph scope relative to the "
        "molecular baseline",
        "Held-out test MRR, model minus MLP",
        floor, label,
    )


# ---------------------------------------------------------- Fig 4.6
def figure_variance_components(components, out_dir):
    fields = (
        ("split_difficulty_sd", "Split difficulty"),
        ("initialisation_restart_sd", "Initialisation"),
        ("graph_contribution", "Graph contribution"),
    )
    checkpoints = [
        c for c in ("best_epoch_MRR", "final_epoch_MRR")
        if c in set(components["checkpoint"])
    ]
    if not checkpoints:
        print("    skipped: no checkpoint rows")
        return

    fig, axes = plt.subplots(
        1, len(checkpoints),
        figsize=(4.0 * len(checkpoints), 2.7), sharex=True,
    )
    axes = [axes] if len(checkpoints) == 1 else list(axes)
    colours = ("#2a78d6", "#eb6834", "#1baf7a")
    titles = {
        "best_epoch_MRR": "Best epoch",
        "final_epoch_MRR": "Final epoch",
    }

    biggest = max(
        abs(float(
            components[components["checkpoint"] == c].iloc[0][k]
        ))
        for c in checkpoints for k, _ in fields
    )

    for ax, checkpoint, letter in zip(axes, checkpoints, "AB"):
        row = components[
            components["checkpoint"] == checkpoint
        ].iloc[0]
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
            [label for _, label in fields] if ax is axes[0] else []
        )
        ax.invert_yaxis()
        ax.set_xlim(0, biggest * 1.32)
        ax.set_xlabel("Validation MRR, absolute magnitude")
        ax.set_title(
            f"{letter}   {titles.get(checkpoint, checkpoint)}",
            loc="left",
        )
        thin_grid(ax)

    fig.suptitle(
        "Variance components in RGCN validation MRR",
        x=0.01, y=1.0, ha="left", va="top",
        fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out_dir, "Figure_4_06_Variance_Components")


# ---------------------------------------------------------- Fig 4.8
def figure_popularity_ranks(cases, out_dir, n_candidates=1717):
    """Objective 4: where the audited pairs sit in the gene prior.

    A log rank axis, because the question is whether a case sits in
    the first handful of a 1,717-gene list or in the body of it, and
    a linear axis compresses the entire interesting region into the
    leftmost one percent.
    """
    if cases is None or cases.empty:
        print("    skipped: no case ranks")
        return

    frame = cases.sort_values("popularity_rank").copy()
    if "gene_symbol" in frame.columns:
        frame["case"] = [
            c if str(sym) in str(c) else f"{c} ({sym})"
            for c, sym in zip(frame["case"], frame["gene_symbol"])
        ]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))

    for fraction, text in (
        (0.01, "top 1%"), (0.10, "top 10%"), (0.50, "median"),
    ):
        x = n_candidates * fraction
        ax.axvline(
            x, color=GRID, linewidth=1.0, linestyle="--", zorder=1,
        )
        ax.annotate(
            text, (x, -0.62), ha="center", va="bottom",
            fontsize=8, color=INK_SOFT, annotation_clip=False,
        )

    for i, (_, row) in enumerate(frame.iterrows()):
        ax.plot(
            [1, row["popularity_rank"]], [i, i],
            color=GRID, linewidth=1.6, zorder=2,
        )
        ax.scatter(
            row["popularity_rank"], i, s=90,
            color=SERIES["RGCN"], edgecolor="white",
            linewidth=1.2, zorder=3,
        )
        ax.annotate(
            f"rank {int(round(row['popularity_rank']))}"
            f"  ({row['train_drugs']:.0f} training drugs)",
            (row["popularity_rank"], i),
            textcoords="offset points", xytext=(12, 0),
            va="center", fontsize=8.5, color=INK,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.8, n_candidates * 2.6)
    ax.set_yticks(range(len(frame)))
    ax.set_yticklabels(frame["case"].tolist())
    ax.set_ylim(len(frame) - 0.5, -0.9)
    ax.set_xlabel(
        f"Gene-popularity rank among {n_candidates:,} candidate "
        "genes (log scale)"
    )
    ax.set_title(
        "Gene-popularity rank of the audited case studies",
        loc="left", pad=16,
    )
    thin_grid(ax)
    save(fig, out_dir, "Figure_4_08_Case_Popularity_Ranks")


# ------------------------------------------------------ supplementary
def figure_relation_inventory(inventory, out_dir):
    """Sorted bar replacing the seed-by-relation heatmap.

    The heatmap's only varying axis was the seed, and edge counts
    barely move across seeds, so every row rendered flat. The
    information was entirely in the row ordering, which is what a
    sorted bar chart shows directly. Reverse relations are mechanical
    duplicates and are excluded.
    """
    if inventory is None or inventory.empty:
        print("    skipped: no relation inventory")
        return
    column = (
        "Directed edges" if "Directed edges" in inventory.columns
        else inventory.columns[-1]
    )
    frame = inventory[
        ~inventory["Relation"].str.startswith("reverse_")
    ]
    grouped = frame.groupby("Relation")[column].mean().sort_values()
    if grouped.empty:
        print("    skipped: no forward relations")
        return

    colours = {}
    if "Source label" in frame.columns:
        colours = (
            frame.groupby("Relation")["Source label"]
            .first().to_dict()
        )
    source_colour = {
        "ClinPGx": "#2a78d6", "STRING": "#eb6834",
        "Reactome": "#1baf7a", "SSI-DDI": "#eda100",
    }

    fig, ax = plt.subplots(
        figsize=(7.8, 0.34 * len(grouped) + 1.8)
    )
    for i, (relation, value) in enumerate(grouped.items()):
        ax.barh(
            i, value, height=0.66,
            color=source_colour.get(
                colours.get(relation), INK_SOFT
            ),
            zorder=2,
        )
        ax.annotate(
            f"{value:,.0f}", (value, i),
            textcoords="offset points", xytext=(6, 0),
            va="center", fontsize=8, color=INK,
        )
    ax.set_xscale("log")
    ax.set_yticks(range(len(grouped)))
    ax.set_yticklabels(
        [r.replace("_", " ") for r in grouped.index], fontsize=8.5
    )
    ax.set_xlim(1, grouped.max() * 4)
    ax.set_xlabel("Mean directed edges across five splits (log scale)")
    ax.set_title(
        "Directed edge counts by forward relation",
        loc="left", pad=12,
    )
    present = [
        s for s in source_colour if s in set(colours.values())
    ]
    if present:
        ax.legend(
            [plt.Rectangle((0, 0), 1, 1, color=source_colour[s])
             for s in present],
            present, loc="lower right", frameon=False, fontsize=8.5,
        )
    thin_grid(ax)
    save(fig, out_dir, "Figure_S1_Relation_Inventory")


def figure_restart_distribution(runs, out_dir):
    if runs is None or "condition" not in runs.columns:
        print("    skipped: no rgcn_v2 runs")
        return
    subset = runs[
        runs["condition"].isin(["heterogeneous", "no_edges"])
    ].dropna(subset=["best_epoch_MRR"])
    if subset.empty:
        print("    skipped: no matching runs")
        return

    seeds = sorted(subset["seed"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    palette = {"heterogeneous": "#2a78d6", "no_edges": "#eb6834"}
    labels = {
        "heterogeneous": "Full heterogeneous graph",
        "no_edges": "No-edge control",
    }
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
        ax.scatter(
            [], [], s=26, color=colour, label=labels[condition]
        )

    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("Drug-disjoint split seed")
    ax.set_ylabel("Validation MRR (best epoch)")
    ax.set_title(
        "RGCN validation MRR by restart and split", loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    thin_grid(ax, axis="y")
    save(fig, out_dir, "Figure_S2_Restart_Distribution")


CAPTIONS = """# Figure captions, final set

Captions carry the method notes and the limitations. Figure titles
state only what is plotted. Interpretation belongs in the body text.

Figure 4.1. Schema of the heterogeneous pharmacogenomic knowledge
graph. Six node types and the relation families connecting them.
Node counts are for the seed 17 view; counts for all five
drug-disjoint views are in Supplementary Table S1.

Figure 4.2. Held-out test performance across five drug-disjoint
splits. Bars are means and error bars are standard deviations across
the five splits, not confidence intervals. The gene-popularity
baseline ranks candidate genes by training frequency alone and never
uses the drug; it is included so that the drug-attributable component
of each model's score can be read directly.

Figure 4.3. Validation and held-out test MRR, means across five
drug-disjoint splits. Hollow markers are validation, filled markers
are held-out test, and whiskers are standard deviations. The
connecting line joins the two aggregate means for one model; it does
not represent paired per-drug trajectories.

Figure 4.4. Graph contribution to validation MRR, computed as the
full heterogeneous graph minus the no-edge control, paired within
each of five splits. Markers are means across splits and whiskers are
standard deviations. The shaded bands are one and two pooled restart
standard deviations, the run-to-run variation measured across
repeated initialisations of identical configurations. The GCN and
GraphSAGE values are recomputed from the corrected v2 runs; the RGAT
and HGT values derive from the v1 runs, which the graph-scope
correction did not affect.

Figure 4.5. Source-ablation effects on RGCN validation MRR, each
condition minus the full graph, paired within each of five splits.
Bands as in Figure 4.4. With five paired observations these
comparisons are reported as effect sizes rather than as hypothesis
tests.

Figure 4.6. Variance components in RGCN validation MRR, from five
restarts in each of five splits. Split difficulty is the standard
deviation across split means, initialisation is the pooled
within-cell standard deviation across restarts, and graph
contribution is the full graph minus the no-edge control. Panels
compare the two checkpoint-selection rules.

Figure 4.7. Architecture and graph scope relative to the molecular
baseline, as held-out test MRR paired within each of five splits.
The STRING-only conditions hold the architecture fixed while
restricting the graph to STRING edges, separating the effect of
architecture from the effect of graph scope. Bands as in Figure 4.4.

Figure 4.8. Gene-popularity rank of the three audited case studies
among 1,717 candidate genes, on a logarithmic scale. Rank is the
position of the gene when candidates are ordered by the number of
training drugs for which they are positive, averaged across the five
splits. Reference lines mark the first, tenth and fiftieth
percentiles of the candidate list. A high-ranking gene is one the
popularity baseline returns for every drug, so a case study at such a
rank cannot be attributed to drug-specific inference.

Supplementary Figure S1. Directed edge counts by forward relation,
mean across five drug-disjoint views, on a logarithmic scale.
Reverse relations are mechanical duplicates of their forward
counterparts and are omitted. Per-seed counts are in Supplementary
Table S2.

Supplementary Figure S2. RGCN validation MRR for every restart, by
split and condition. Points are individual runs and bars are cell
means. The spread within a split and condition is the initialisation
noise reported in Figure 4.6.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats", default="artifacts/analysis/stats_v4")
    parser.add_argument(
        "--per-seed",
        default=(
            "artifacts/phase_c/final_test_evaluation_v2/"
            "per_seed_metrics.csv"
        ),
    )
    parser.add_argument(
        "--popularity",
        default="artifacts/baselines/gene_popularity_v3",
    )
    parser.add_argument(
        "--case-ranks", default=None,
        help="defaults to <popularity>/case_study_ranks.csv",
    )
    parser.add_argument("--out", default="artifacts/phase_c/figures_v4")
    args = parser.parse_args()

    stats_dir = Path(args.stats)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    floor, floor_label = restart_sd_from(stats_dir)
    print("FIGURES, VERSION 4")
    print(
        f"  noise-floor band: {floor:.4f} ({floor_label})" if floor
        else "  no restart SD found; forests will have no band"
    )

    per_seed = read(args.per_seed)
    popularity = read(Path(args.popularity) / "per_seed_metrics.csv")
    if per_seed is not None and popularity is not None:
        per_seed = with_popularity(per_seed, popularity)
        print("  gene-popularity baseline included")
    elif per_seed is not None:
        print(
            "  gene-popularity baseline NOT found; run "
            "scripts/baselines/gene_popularity_v2.py first"
        )

    effects = read(stats_dir / "objective3_effect_tests.csv")
    components = read(stats_dir / "variance_components_rgcn_v2.csv")
    runs = read(stats_dir / "rgcn_v2_runs.csv")
    cases = read(
        args.case_ranks
        or Path(args.popularity) / "case_study_ranks.csv"
    )
    inventory = read(FROZEN / "O1_Relation_Source_Inventory.csv")

    jobs = (
        ("4.2  held-out performance",
         lambda: figure_heldout_metrics(per_seed, out_dir), per_seed),
        ("4.3  validation and test MRR",
         lambda: figure_validation_test(per_seed, out_dir), per_seed),
        ("4.4  graph contribution",
         lambda: figure_graph_contribution(
             effects, out_dir, floor, floor_label), effects),
        ("4.5  source ablations",
         lambda: figure_source_ablations(
             effects, out_dir, floor, floor_label), effects),
        ("4.6  variance components",
         lambda: figure_variance_components(components, out_dir),
         components),
        ("4.7  graph scope",
         lambda: figure_graph_scope(
             per_seed, out_dir, floor, floor_label), per_seed),
        ("4.8  case popularity ranks",
         lambda: figure_popularity_ranks(cases, out_dir), cases),
        ("S1   relation inventory",
         lambda: figure_relation_inventory(inventory, out_dir),
         inventory),
        ("S2   restart distribution",
         lambda: figure_restart_distribution(runs, out_dir), runs),
    )

    for name, job, requirement in jobs:
        print(f"\n  Figure {name}")
        if requirement is None:
            print("    skipped: input missing")
            continue
        try:
            job()
        except Exception:
            print("    FAILED:")
            print("      " + traceback.format_exc().replace(
                "\n", "\n      "
            ))

    (out_dir / "CAPTION_GUIDE_v4.md").write_text(CAPTIONS)
    print(f"\n  wrote CAPTION_GUIDE_v4.md")
    print(
        "\n  Figure 4.1 (schema) is drawn by hand, not generated; "
        "see Figure_4_01_Schema.svg"
    )
    print(f"\nWrote figures to {out_dir}")


if __name__ == "__main__":
    main()
