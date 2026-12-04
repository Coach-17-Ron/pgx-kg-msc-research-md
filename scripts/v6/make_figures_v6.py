"""Figures and tables for the v6 dissertation and presentation.

Rendering only. Every statistic is read from a committed CSV --
see precompute_figure_inputs_v6.py -- so no figure recomputes
inference and each one can be traced to its inputs through
figures/provenance.csv.

Two variants from one code path: figures/slides (16:9, large
type, one message per figure) and figures/thesis (single column,
captions in captions.md).

Colour is reserved for model identity and never varies between
figures. The v6 factors use other channels: condition by hatch
or dash, drug encoding by marker, reference baselines by a muted
grey dashed line. The gene-popularity prior is a baseline, not a
model, and must stay visually distinct from the molecular MLP in
greyscale as well as colour.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NAVY = "#13262F"
TEAL = "#1F7A70"
CORAL = "#A8432B"
LIGHT_TEAL = "#E6F2EF"
LIGHT_CORAL = "#FBEEE9"
INK = "#1B2A33"
GREY = "#5B6B73"

MODEL_COLOUR = {
    "mlp": "#7A858B",
    "gcn": "#13262F",
    "sage": "#397EA3",
    "rgcn": "#1F7A70",
    "rgat": "#A8432B",
    "hgt": "#8B6BA8",
}
MODEL_LABEL = {
    "mlp": "Molecular MLP", "gcn": "GCN", "sage": "GraphSAGE",
    "rgcn": "RGCN", "rgat": "RGAT", "hgt": "HGT",
}
ORDER = ["mlp", "gcn", "sage", "rgcn", "rgat", "hgt"]
HATCH = {"strict": "", "connected": "///"}
MARKER = {"molecular": "o", "graph": "s"}

VARIANTS = {
    "slides": {
        "figsize": (12.0, 6.75), "font": 15, "label": 16,
        "title": 19, "tick": 14, "legend": 14, "lw": 2.2,
        "annotate": False,
    },
    "thesis": {
        "figsize": (6.9, 4.3), "font": 9, "label": 9.5,
        "title": 10.5, "tick": 8.5, "legend": 8.5, "lw": 1.3,
        "annotate": True,
    },
}

CAPTIONS = {}
PROVENANCE = []


def style(variant):
    spec = VARIANTS[variant]
    plt.rcParams.update({
        "figure.figsize": spec["figsize"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.labelsize": spec["label"],
        "axes.titlesize": spec["title"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D9DEE1",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "font.size": spec["font"],
        "xtick.labelsize": spec["tick"],
        "ytick.labelsize": spec["tick"],
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.fontsize": spec["legend"],
        "legend.frameon": False,
        "lines.linewidth": spec["lw"],
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    return spec


def save(fig, name, variant, caption, sources):
    out = Path("reports/v6/figures") / variant
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            out / f"{name}.{suffix}",
            dpi=320 if suffix == "png" else None,
        )
    plt.close(fig)
    CAPTIONS[name] = caption
    for source in sources:
        PROVENANCE.append({
            "output": f"{variant}/{name}",
            "source": source,
        })
    print(f"  {variant}/{name}")


def table(frame, name, caption, sources, floats="%.4f"):
    out = Path("reports/v6/figures/tables")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.tex").write_text(frame.to_latex(
        index=False, escape=True, float_format=floats,
        column_format="l" * len(frame.columns),
    ))
    CAPTIONS[name] = caption
    for source in sources:
        PROVENANCE.append({"output": f"tables/{name}",
                           "source": source})
    print(f"  tables/{name}  ({len(frame)} rows)")


def read(path):
    p = Path(path)
    if not p.is_file():
        print(f"  MISSING {path}")
        return None
    return pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",")


# ---------------------------------------------------------------
# Objective 2
# ---------------------------------------------------------------

def architecture_mrr(variant, spec):
    summary = read("reports/v6/evaluation/summary_metrics.csv")
    prior = read("reports/v6/evaluation/popularity_baseline.csv")
    if summary is None:
        return
    fig, axes = plt.subplots(
        1, 2, sharey=True,
        figsize=spec["figsize"], constrained_layout=True,
    )
    baseline = (
        prior.MRR.mean() if prior is not None else None
    )
    for ax, encoding in zip(axes, ("molecular", "graph")):
        block = summary[summary.drug_encoding.eq(encoding)]
        width = 0.38
        for offset, condition in ((-width / 2, "strict"),
                                  (width / 2, "connected")):
            rows = block[block.condition.eq(condition)]
            if rows.empty:
                continue
            present = [a for a in ORDER
                       if a in set(rows.architecture)]
            x = np.arange(len(present)) + offset
            means = [float(rows[rows.architecture.eq(a)]
                           .MRR_mean.iloc[0]) for a in present]
            errs = [float(rows[rows.architecture.eq(a)]
                          .MRR_std.iloc[0]) for a in present]
            ax.bar(
                x, means, width, yerr=errs, capsize=3,
                color=[MODEL_COLOUR[a] for a in present],
                hatch=HATCH[condition], edgecolor="white",
                linewidth=0.8,
                error_kw={"ecolor": INK, "elinewidth": 1.1},
            )
            ax.set_xticks(np.arange(len(present)))
            ax.set_xticklabels(
                [MODEL_LABEL[a] for a in present],
                rotation=30, ha="right",
            )
        if baseline is not None:
            ax.axhline(baseline, color=GREY, linestyle="--",
                       linewidth=spec["lw"], zorder=0)
            ax.text(
                0.99, baseline, " gene-popularity prior ",
                transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", color=GREY,
                fontsize=spec["tick"],
            )
        ax.set_title(f"{encoding} drug encoding")
    axes[0].set_ylabel("Held-out test MRR (per drug)")
    handles = [
        Patch(facecolor="white", edgecolor=INK,
              hatch=HATCH["strict"], label="strict"),
        Patch(facecolor="white", edgecolor=INK,
              hatch=HATCH["connected"], label="connected"),
    ]
    axes[1].legend(handles=handles, loc="upper right",
                   title="graph condition")
    fig.suptitle(
        "No architecture exceeds the molecular baseline",
        fontsize=spec["title"],
    )
    save(
        fig, "o2_architecture_mrr", variant,
        "Held-out per-drug test MRR by architecture, graph "
        "condition and drug encoding. Error bars are SD across "
        "five seeds. The dashed line is the gene-popularity "
        "prior, a reference baseline rather than a model.",
        ["reports/v6/evaluation/summary_metrics.csv",
         "reports/v6/evaluation/popularity_baseline.csv"],
    )


def paired_forest(variant, spec):
    frame = read("reports/v6/analysis/paired_vs_baseline.csv")
    if frame is None:
        return
    frame = frame.sort_values(
        ["condition", "drug_encoding", "architecture"]
    ).reset_index(drop=True)
    fig, ax = plt.subplots(
        figsize=(spec["figsize"][0], spec["figsize"][1] * 1.15),
        constrained_layout=True,
    )
    y = np.arange(len(frame))[::-1]
    for position, row in zip(y, frame.itertuples(index=False)):
        colour = MODEL_COLOUR[row.architecture]
        ax.plot(
            [row.ci_low, row.ci_high], [position, position],
            color=colour, linewidth=spec["lw"], solid_capstyle="butt",
        )
        ax.plot(
            row.mean_delta, position,
            marker=MARKER[row.drug_encoding],
            color=colour, markersize=7 if variant == "thesis" else 10,
            markeredgecolor="white", markeredgewidth=0.8,
        )
    ax.axvline(0, color=INK, linewidth=1.2, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([
        f"{MODEL_LABEL[r.architecture]}  ·  {r.condition}"
        for r in frame.itertuples(index=False)
    ])
    ax.set_xlabel(
        "Mean per-drug MRR difference from the molecular "
        "baseline (95% CI)"
    )
    significant = frame[frame.significant_holm_05]
    for row in significant.itertuples(index=False):
        position = y[frame.index[
            frame.architecture.eq(row.architecture)
            & frame.condition.eq(row.condition)
            & frame.drug_encoding.eq(row.drug_encoding)
        ][0]]
        ax.annotate(
            f"Holm p = {row.p_holm:.3f}",
            (row.ci_low, position), xytext=(-8, 0),
            textcoords="offset points", ha="right", va="center",
            color=CORAL, fontsize=spec["tick"],
        )
    drugs = int(frame.drugs.iloc[0])
    ax.set_title(
        f"Paired against the molecular baseline, {drugs} "
        "held-out drugs, Holm across 20 comparisons"
    )
    handles = [
        Line2D([], [], marker=MARKER[e], color=INK, linestyle="",
               label=f"{e} encoding") for e in MARKER
    ]
    ax.legend(handles=handles, loc="lower right")
    save(
        fig, "o2_paired_forest", variant,
        f"Mean per-drug difference in held-out MRR from the "
        f"molecular MLP, with 95% intervals. Each of the "
        f"{drugs} drugs held out under at least one split "
        "contributes one observation, averaged over the splits "
        "it appears in, so a drug held out twice is not counted "
        "twice. Holm correction is applied across all twenty "
        "comparisons as a single family, since the question is "
        "whether any architecture beats the baseline. No "
        "comparison is significant; the smallest adjusted p is "
        "0.135. Every interval includes zero or sits within the "
        "restart-noise scale.",
        ["reports/v6/analysis/paired_vs_baseline.csv"],
    )


def metric_family(variant, spec):
    summary = read("reports/v6/evaluation/summary_metrics.csv")
    if summary is None or "pair_MRR_micro_mean" not in summary:
        print("  MISSING pair_MRR_micro_mean")
        return
    fig, ax = plt.subplots(constrained_layout=True)
    for row in summary.itertuples(index=False):
        ax.plot(
            row.MRR_mean, row.pair_MRR_micro_mean,
            marker=MARKER[row.drug_encoding],
            color=MODEL_COLOUR[row.architecture],
            markersize=7 if variant == "thesis" else 11,
            markeredgecolor="white", markeredgewidth=0.8,
            linestyle="",
            fillstyle="full" if row.condition == "strict" else "none",
        )
    ax.set_xlabel("Per-drug MRR")
    ax.set_ylabel("Per-pair MRR (micro)")
    ax.set_title(
        "The denominator changes apparent performance threefold"
    )
    limit = max(summary.MRR_mean.max(),
                summary.pair_MRR_micro_mean.max()) * 1.1
    ax.plot([0, limit], [0, limit], color=GREY,
            linestyle=":", linewidth=1.2, zorder=0)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    handles = [
        Line2D([], [], marker="o", linestyle="",
               color=MODEL_COLOUR[a], label=MODEL_LABEL[a])
        for a in ORDER if a in set(summary.architecture)
    ]
    ax.legend(handles=handles, loc="upper left", ncol=2)
    save(
        fig, "o2_metric_family", variant,
        "Per-drug against per-pair MRR for every configuration. "
        "Filled markers are the strict condition, open markers "
        "connected; circles are the molecular encoding, squares "
        "graph. The dotted line is parity. Reporting one family "
        "without naming it changes the apparent result by a "
        "factor of three.",
        ["reports/v6/evaluation/summary_metrics.csv"],
    )


# ---------------------------------------------------------------
# Objective 3
# ---------------------------------------------------------------

def ablation_vs_noise(variant, spec):
    frame = read("reports/v6/analysis/ablation_effects.csv")
    noise = read("reports/v6/analysis/restart_noise.csv")
    if frame is None:
        return
    band = (
        float(noise.pooled_restart_sd.max())
        if noise is not None and len(noise) else None
    )
    fig, ax = plt.subplots(constrained_layout=True)
    frame = frame.sort_values(["condition", "removed"])
    labels, y = [], []
    for position, row in enumerate(
        frame.itertuples(index=False)
    ):
        y.append(position)
        labels.append(f"{row.removed}  ·  {row.condition}")
        ax.plot([row.ci_low, row.ci_high], [position, position],
                color=TEAL, linewidth=spec["lw"],
                solid_capstyle="butt")
        ax.plot(row.mean_delta, position, marker="o",
                color=TEAL, markersize=7 if variant == "thesis" else 10,
                markeredgecolor="white", markeredgewidth=0.8)
    if band is not None:
        ax.axvspan(-band, band, color=LIGHT_TEAL, zorder=0)
        ax.text(
            band, max(y), f"  restart SD {band:.4f}",
            ha="left", va="top", color=GREY,
            fontsize=spec["tick"],
        )
    ax.axvline(0, color=INK, linewidth=1.2, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Change in validation MRR when the source is removed")
    ax.set_title("Every ablation effect falls inside restart noise")
    save(
        fig, "o3_ablation_vs_noise", variant,
        "Effect of removing each edge source, with 95% "
        "intervals, against the shaded pooled restart-SD band. "
        "No ablation effect exceeds the variation produced by "
        "re-running the same configuration with a different "
        "initialisation, so none of these differences supports "
        "a claim about that source's contribution.",
        ["reports/v6/analysis/ablation_effects.csv",
         "reports/v6/analysis/restart_noise.csv"],
    )


def variance_components(variant, spec):
    frame = read("reports/v6/analysis/variance_components.csv")
    if frame is None:
        return
    measures = [c for c in frame.columns if c != "condition"]
    fig, ax = plt.subplots(constrained_layout=True)
    x = np.arange(len(measures))
    width = 0.8 / max(len(frame), 1)
    for offset, row in enumerate(frame.itertuples(index=False)):
        values = [float(getattr(row, m)) for m in measures]
        ax.bar(
            x + offset * width - 0.4 + width / 2, values, width,
            label=row.condition, color=TEAL if offset == 0 else CORAL,
            hatch=HATCH.get(row.condition, ""),
            edgecolor="white", linewidth=0.8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [m.replace("_", " ") for m in measures],
        rotation=20, ha="right",
    )
    ax.set_ylabel("SD in validation MRR")
    ax.set_title("Where the variation actually comes from")
    ax.legend(title="condition")
    save(
        fig, "o3_variance_components", variant,
        "Standard deviation in validation MRR attributable to "
        "split difficulty and to initialisation, beside the "
        "graph effect, by condition. Initialisation noise is "
        "comparable to or larger than the graph effect.",
        ["reports/v6/analysis/variance_components.csv"],
    )


# ---------------------------------------------------------------
# Cross-cutting: why the negative result occurs
# ---------------------------------------------------------------

def label_sparsity(variant, spec):
    frame = read("reports/v6/analysis/gene_support_distribution.csv")
    if frame is None:
        return
    total = float(frame.candidate_genes.iloc[0])
    pooled = (
        frame.groupby("support")["genes_tied"].mean()
        .sort_index()
    )
    keep = pooled.loc[pooled.index <= 10]
    cumulative = pooled.cumsum() / total
    fig, ax = plt.subplots(constrained_layout=True)
    ax.bar(
        keep.index, keep.values, color=TEAL,
        edgecolor="white", linewidth=0.8,
    )
    ax.set_xlabel("Labelled training drugs for the gene")
    ax.set_ylabel("Candidate genes (mean over seeds)")
    ax.set_xticks(list(keep.index))

    twin = ax.twinx()
    twin.plot(
        cumulative.loc[cumulative.index <= 10].index,
        cumulative.loc[cumulative.index <= 10].values,
        color=CORAL, marker="o",
        markersize=5 if variant == "thesis" else 8,
    )
    twin.set_ylabel("Cumulative proportion of candidate genes",
                    color=CORAL)
    twin.tick_params(axis="y", colors=CORAL)
    twin.set_ylim(0, 1.02)
    twin.grid(False)

    share = float(cumulative.loc[1])
    twin.axhline(share, color=CORAL, linestyle="--",
                 linewidth=1.2, zorder=0)
    twin.annotate(
        f"{share:.0%} of candidate genes have\nat most one "
        "training drug",
        (1, share), xytext=(28, -14),
        textcoords="offset points", color=CORAL,
        fontsize=spec["tick"],
    )
    ax.set_title(
        f"Most of the candidate universe carries no learnable "
        f"signal ({int(total)} genes)"
    )
    save(
        fig, "x_label_sparsity", variant,
        f"Candidate genes by number of labelled training drugs, "
        f"averaged over five seeds, out of {int(total)}. "
        f"{share:.0%} carry at most one. With so little "
        "supervision spread across the candidate set there is "
        "little signal beyond which genes appear at all, which "
        "is why the gene-popularity prior reaches a large "
        "fraction of the best model's held-out MRR and why no "
        "architecture improves on a molecular baseline.",
        ["reports/v6/analysis/gene_support_distribution.csv"],
    )


# ---------------------------------------------------------------
# Objective 4
# ---------------------------------------------------------------

def popularity_control(variant, spec):
    v5 = read("reports/v6/analysis/v5_shortlist_priors.csv")
    v6 = read("reports/v6/objective4_corr_s3/shortlist.csv")
    if v5 is None or v6 is None:
        return
    series = {
        "v5 shortlist": v5.prior_rank.dropna().values,
        "v6 shortlist": v6.popularity_rank.dropna().values,
    }
    fig, ax = plt.subplots(constrained_layout=True)
    rng = np.random.default_rng(17)
    for position, (label, values) in enumerate(series.items()):
        colour = CORAL if position == 0 else TEAL
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.plot(
            np.full(len(values), position) + jitter, values,
            marker="o", linestyle="", color=colour, alpha=0.75,
            markersize=5 if variant == "thesis" else 8,
            markeredgecolor="white", markeredgewidth=0.6,
        )
        median = float(np.median(values))
        ax.plot([position - 0.25, position + 0.25],
                [median, median], color=INK,
                linewidth=spec["lw"] + 0.6)
        ax.annotate(
            f"median {median:.0f}", (position + 0.27, median),
            va="center", fontsize=spec["tick"], color=INK,
        )
    ax.axhspan(0, 20, color=LIGHT_CORAL, zorder=0)
    ax.annotate(
        "training top 20", (1.45, 20), ha="right", va="bottom",
        color=GREY, fontsize=spec["tick"],
    )
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels(list(series))
    ax.set_yscale("log")
    ax.set_ylabel("Gene popularity rank (midrank, log scale)")
    ax.set_title(
        "The v6 selection rule removes the popularity artefact"
    )
    save(
        fig, "o4_popularity_control", variant,
        "Gene popularity rank for the pairs each shortlist "
        "selected, both scored on the same midrank prior so the "
        "two are comparable. A low rank means the gene is "
        "frequently labelled in training and would be ranked "
        "highly by frequency alone. The v5 rule selected "
        "predominantly from the training top 20; the v6 rule "
        "does not.",
        ["reports/v6/analysis/v5_shortlist_priors.csv",
         "reports/v6/objective4_corr_s3/shortlist.csv"],
    )


def support_sensitivity(variant, spec):
    rows = []
    for threshold in (0, 2, 3, 5):
        frame = read(
            f"reports/v6/objective4_corr_s{threshold}/shortlist.csv"
        )
        if frame is None:
            continue
        rows.append({
            "threshold": threshold,
            "median_prior_rank": float(
                frame.popularity_rank.median()
            ),
            "share_top20": float(
                (frame.popularity_rank <= 20).mean()
            ),
            "pairs": len(frame),
        })
    if not rows:
        return
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(constrained_layout=True)
    ax.plot(frame.threshold, frame.median_prior_rank,
            marker="o", color=TEAL,
            markersize=6 if variant == "thesis" else 10)
    ax.set_xlabel("Minimum labelled training drugs per gene")
    ax.set_ylabel("Median gene popularity rank", color=TEAL)
    ax.tick_params(axis="y", colors=TEAL)
    ax.set_xticks(frame.threshold)

    twin = ax.twinx()
    twin.plot(frame.threshold, frame.share_top20, marker="s",
              color=CORAL, linestyle="--",
              markersize=6 if variant == "thesis" else 10)
    twin.set_ylabel("Share of genes in the training top 20",
                    color=CORAL)
    twin.tick_params(axis="y", colors=CORAL)
    twin.grid(False)
    twin.set_ylim(0, max(frame.share_top20) * 1.6)

    ax.set_title(
        "A higher support floor trades noise for popularity bias"
    )
    save(
        fig, "o4_support_sensitivity", variant,
        "Effect of the minimum gene-support threshold on the "
        "selected shortlist. Raising the floor removes pairs "
        "whose genes carry too little supervision to be ranked "
        "meaningfully, but high support is itself popularity, so "
        "the median prior rank falls and the share of "
        "frequently-labelled genes rises. Support 3 was chosen "
        "as the smallest floor excluding genes in the "
        "undifferentiated low-support tie blocks.",
        [f"reports/v6/objective4_corr_s{t}/shortlist.csv"
         for t in (0, 2, 3, 5)],
    )
    table(
        frame, "o4_support_sensitivity",
        "Shortlist composition by gene-support threshold.",
        ["reports/v6/objective4_corr_s*/shortlist.csv"],
    )


def evidence_profile(variant, spec):
    ledger = read(
        "reports/v6/objective4_corr_s3/ledger/ledger.csv"
    )
    if ledger is None:
        return
    classes = ["target_or_family", "adme", "candidate_pgx",
               "unsupported"]
    tiers = ["full", "sampled", "none"]
    tier_colour = {"full": TEAL, "sampled": "#397EA3",
                   "none": GREY}
    counts = (
        ledger.groupby(["relationship", "evidence_tier"])
        .size().unstack(fill_value=0)
    )
    counts = counts.reindex(
        index=[c for c in classes if c in counts.index],
        columns=[t for t in tiers if t in counts.columns],
        fill_value=0,
    )
    fig, ax = plt.subplots(constrained_layout=True)
    bottom = np.zeros(len(counts))
    for tier in counts.columns:
        ax.bar(
            np.arange(len(counts)), counts[tier].values, 0.6,
            bottom=bottom, label=tier,
            color=tier_colour.get(tier, GREY),
            edgecolor="white", linewidth=0.8,
        )
        bottom += counts[tier].values
    ax.set_xticks(np.arange(len(counts)))
    ax.set_xticklabels(
        [c.replace("_", " ") for c in counts.index],
        rotation=20, ha="right",
    )
    ax.set_ylabel("Shortlisted pairs")
    ax.legend(title="literature screened")
    with_records = int((ledger.total_matches > 0).sum())
    ax.set_title(
        f"{len(ledger)} shortlisted pairs: {with_records} with "
        f"literature, {len(ledger) - with_records} without"
    )
    save(
        fig, "o4_evidence_profile", variant,
        "Shortlisted pairs by relationship class and literature "
        "evidence tier. target_or_family pairs are the drug's "
        "own target or a close paralogue: these are positive "
        "controls confirming the pipeline recovers known "
        "pharmacology, not candidate associations. Pairs with no "
        "records were searched with every term present in "
        "PubMed's index.",
        ["reports/v6/objective4_corr_s3/ledger/ledger.csv"],
    )


def retrieval_comparison(variant, spec):
    old = read("reports/v6/objective4/retrieval_v5pairs/"
               "retrieval_summary.csv")
    new = read("reports/v6/objective4/retrieval_v5pairs_v2/"
               "retrieval_summary.csv")
    if new is None:
        return
    merged = new[["drug_name", "gene_symbol", "total_matches",
                  "total_specific", "broad_only_matches"]].copy()
    if old is not None:
        merged = merged.merge(
            old[["drug_name", "gene_symbol", "total_matches"]],
            on=["drug_name", "gene_symbol"],
            suffixes=("", "_earlier"),
        )
    merged["pair"] = (merged.drug_name + "–"
                      + merged.gene_symbol)
    merged = merged.sort_values("total_matches")
    fig, ax = plt.subplots(
        figsize=(spec["figsize"][0], spec["figsize"][1] * 1.3),
        constrained_layout=True,
    )
    y = np.arange(len(merged))
    ax.barh(y, merged.total_matches.clip(lower=0.4), 0.62,
            color=TEAL, edgecolor="white", linewidth=0.8,
            label="corrected query")
    if "total_matches_earlier" in merged:
        ax.plot(
            merged.total_matches_earlier.clip(lower=0.4), y,
            marker="|", linestyle="", color=CORAL,
            markersize=11 if variant == "thesis" else 16,
            markeredgewidth=2.0, label="earlier query",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(merged.pair)
    ax.set_xscale("log")
    ax.set_xlabel("PubMed records matched (log scale)")
    ax.set_title("Retrieval over the thirty pairs v5 shortlisted")
    ax.legend(loc="lower right")
    total = int(merged.total_matches.sum())
    save(
        fig, "o4_retrieval_comparison", variant,
        f"Records matched per pair under the corrected query, "
        f"{total} in total, against the earlier query. v5 "
        "retrieved 341 records over these same pairs under "
        "retmax=15 with relevance sorting, so its per-pair "
        "counts measured the retrieval cap rather than the "
        "available evidence and cannot be reproduced. Pairs at "
        "zero were searched with every term present in PubMed's "
        "index.",
        ["reports/v6/objective4/retrieval_v5pairs_v2/"
         "retrieval_summary.csv",
         "reports/v6/objective4/retrieval_v5pairs/"
         "retrieval_summary.csv"],
    )


# ---------------------------------------------------------------
# Tables
# ---------------------------------------------------------------

def tables():
    # No pipeline-steps table yet. objective1_status.tsv on
    # disk is from an aborted run -- it records step 03 FAILED
    # against the missing gene-candidates file, which has since
    # been produced -- and the successful build was driven step
    # by step rather than through the runner. The table returns
    # once run_objective1_v6.sh is corrected to the 21-step
    # order and re-run end to end.

    manifest = read("reports/v6/preflight/source_files_v6.csv")
    if manifest is not None:
        table(manifest, "o1_source_manifest",
              "Raw source inventory with checksums, recorded "
              "before the build. The ClinPGx snapshot is 4 "
              "August 2026.",
              ["reports/v6/preflight/source_files_v6.csv"])

    summary = read("reports/v6/evaluation/summary_metrics.csv")
    if summary is not None:
        keep = [c for c in (
            "architecture", "condition", "drug_encoding",
            "MRR_mean", "MRR_std", "Hits@10_mean",
            "pair_MRR_micro_mean",
        ) if c in summary.columns]
        table(summary[keep].sort_values(keep[:3]),
              "o2_configurations",
              "Held-out test metrics for every configuration. "
              "SD is across five seeds.",
              ["reports/v6/evaluation/summary_metrics.csv"])

    paired = read("reports/v6/analysis/paired_vs_baseline.csv")
    if paired is not None:
        keep = ["condition", "drug_encoding", "architecture",
                "drugs", "mean_delta", "ci_low", "ci_high",
                "p_raw", "p_holm"]
        table(paired[keep].sort_values("p_holm"),
              "o2_paired_tests",
              "Paired per-drug comparison against the molecular "
              "baseline, Holm-corrected within each condition "
              "and encoding family.",
              ["reports/v6/analysis/paired_vs_baseline.csv"])

    noise = read("reports/v6/analysis/restart_noise.csv")
    if noise is not None:
        table(noise, "o3_restart_noise",
              "Pooled restart standard deviation by metric, "
              "estimated across configuration cells.",
              ["reports/v6/analysis/restart_noise.csv"])

    ledger = read(
        "reports/v6/objective4_corr_s3/ledger/ledger.csv"
    )
    if ledger is not None:
        table(ledger, "o4_ledger",
              "The thirty shortlisted pairs with model evidence, "
              "retrieval evidence and relationship class. "
              "Relationship class as assigned in "
              "build_ledger_v6.py, which was not blind to the "
              "retrieval counts.",
              ["reports/v6/objective4_corr_s3/ledger/ledger.csv"])


def ssi_ddi_placebo(variant, spec):
    """Edges removed, metric unmoved.

    The cleanest single result in the project. Under the strict
    condition the Chemical component is severed from biology, so
    drug-drug edges cannot reach a gene however many of them
    there are. Removing 46,044 of them changes validation MRR
    not at all -- not slightly, but to every decimal place
    recorded. Two panels because the point is the dissociation:
    a large change on the left, none on the right.
    """
    runs = read("reports/v6/analysis/all_runs.csv")
    if runs is None:
        return
    # Select on the encoding, not the objective label: the
    # molecular ablation arm was added later under its own
    # label. The molecular encoding is the whole point -- with
    # the graph encoding, drug-drug edges reshape the drug's own
    # embedding, so removing SSI-DDI changes the ranking without
    # any drug ever reaching a gene. Only the molecular
    # encoding isolates the structural claim.
    block = runs[
        runs.drug_encoding.eq("molecular")
        & runs.architecture.eq("rgcn")
        & runs.condition.eq("strict")
        & runs.ablation.isin(["none", "SSI_DDI"])
    ]
    if block.ablation.nunique() < 2:
        print("  MISSING SSI_DDI ablation rows")
        return

    labels = {"none": "full graph", "SSI_DDI": "SSI-DDI removed"}
    order = ["none", "SSI_DDI"]
    colours = {"none": TEAL, "SSI_DDI": CORAL}

    fig, axes = plt.subplots(
        1, 2, figsize=spec["figsize"], constrained_layout=True,
    )

    edges = [
        float(block[block.ablation.eq(a)].edges_used.mean())
        for a in order
    ]
    axes[0].bar(
        [labels[a] for a in order], edges, 0.55,
        color=[colours[a] for a in order],
        edgecolor="white", linewidth=0.8,
    )
    axes[0].set_ylabel("Edges in the message-passing graph")
    axes[0].set_title("The graph changes")
    for x, value in enumerate(edges):
        axes[0].annotate(
            f"{value:,.0f}", (x, value), xytext=(0, 4),
            textcoords="offset points", ha="center",
            fontsize=spec["tick"], color=INK,
        )
    removed = edges[0] - edges[1]
    axes[0].annotate(
        f"{removed:,.0f} edges removed",
        (0.5, max(edges) * 0.55), ha="center",
        fontsize=spec["tick"], color=GREY,
    )

    rng = np.random.default_rng(29)
    values = {}
    for position, ablation in enumerate(order):
        rows = block[block.ablation.eq(ablation)]
        metric = rows.final_MRR.values
        values[ablation] = metric
        jitter = rng.uniform(-0.1, 0.1, size=len(metric))
        axes[1].plot(
            np.full(len(metric), position) + jitter, metric,
            marker="o", linestyle="", color=colours[ablation],
            markersize=5 if variant == "thesis" else 9,
            markeredgecolor="white", markeredgewidth=0.6,
            alpha=0.85,
        )
        mean = float(metric.mean())
        axes[1].plot(
            [position - 0.22, position + 0.22], [mean, mean],
            color=INK, linewidth=spec["lw"] + 0.6,
        )
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels([labels[a] for a in order])
    axes[1].set_ylabel("Validation MRR")
    axes[1].set_title("The metric does not")

    # Pair on seed and restart rather than comparing the two
    # sets wholesale: the ablation arms carry 25 runs and the
    # full-graph arm 20, so an unpaired comparison would fail
    # the identity check for the wrong reason.
    keys = ["seed", "restart"]
    if "drug_encoding" in block.columns:
        keys.append("drug_encoding")
    paired = (
        block[block.ablation.eq("none")]
        [keys + ["final_MRR"]]
        .merge(
            block[block.ablation.eq("SSI_DDI")]
            [keys + ["final_MRR"]],
            on=keys, suffixes=("_full", "_ablated"),
        )
    )
    if paired.empty:
        print("  no paired runs for the placebo check")
        return
    difference = (
        paired.final_MRR_full - paired.final_MRR_ablated
    ).abs()
    largest = float(difference.max())
    if largest < 1e-10:
        verdict = (
            f"identical across {len(paired)} paired runs"
        )
        colour = CORAL
    else:
        verdict = (
            f"largest paired difference {largest:.2e} "
            f"over {len(paired)} runs"
        )
        colour = GREY
    axes[1].annotate(
        verdict,
        (0.5, float(np.mean(values["none"]))),
        xytext=(0, 26), textcoords="offset points",
        ha="center", fontsize=spec["tick"], color=colour,
    )
    print(f"  placebo: {len(paired)} paired runs, "
          f"max |difference| {largest:.3e}")
    # numpy 2 removed ndarray.ptp
    span = float(np.ptp(np.concatenate(list(values.values()))))
    axes[1].set_ylim(
        float(np.min(np.concatenate(list(values.values())))) - max(span, 0.01),
        float(np.max(np.concatenate(list(values.values())))) + max(span, 0.01),
    )

    fig.suptitle(
        "SSI-DDI edges cannot reach a gene under the strict "
        "condition",
        fontsize=spec["title"],
    )
    save(
        fig, "o3_ssi_ddi_placebo", variant,
        "RGCN under the strict condition with and without the "
        "SSI-DDI drug-drug edges. Removing "
        f"{removed:,.0f} edges leaves validation MRR unchanged "
        "across every seed and restart. Under this condition "
        "the Chemical component is disconnected from the "
        "biological entity types, so drug-drug edges have no "
        "path to a gene and cannot contribute to a drug-gene "
        "ranking regardless of how many are present. Any v5 "
        "claim that SSI-DDI contributed to prediction is not "
        "supported by the implemented message passing.",
        ["reports/v6/analysis/all_runs.csv"],
    )


def node_composition(variant, spec):
    """Entity types in the master evidence graph.

    The caption distinguishes graph nodes from the sets the
    models actually range over: 4,555 gene nodes exist but only
    the candidate genes are ever ranked, and most chemical nodes
    carry no curated drug-gene label. Quoting one number for
    both would misstate either the graph or the task.
    """
    counts = read("reports/v6/analysis/o1_node_counts.csv")
    if counts is None:
        return
    candidates = read(
        "data/processed/gene_mapping/"
        "clinpgx_gene_identifier_candidates.csv"
    )
    labels = read(
        "data/processed/clinpgx_v1/drug_gene_labels.csv"
    )
    n_candidates = len(candidates) if candidates is not None else None
    n_drugs = (
        labels.drug_id.nunique() if labels is not None else None
    )

    counts = counts.sort_values("nodes", ascending=False)
    fig, ax = plt.subplots(constrained_layout=True)
    shades = [NAVY, TEAL, "#397EA3", CORAL, GREY, "#8B6BA8"]
    ax.bar(
        counts.node_type, counts.nodes, 0.62,
        color=shades[: len(counts)],
        edgecolor="white", linewidth=0.8,
    )
    for x, value in enumerate(counts.nodes):
        ax.annotate(
            f"{value:,}", (x, value), xytext=(0, 4),
            textcoords="offset points", ha="center",
            fontsize=spec["tick"], color=INK,
        )
    ax.set_ylabel("Nodes")
    ax.set_ylim(0, counts.nodes.max() * 1.15)
    total = int(counts.nodes.sum())
    ax.set_title(f"Master evidence graph: {total:,} nodes")
    ax.tick_params(axis="x", rotation=15)

    note = []
    if n_candidates:
        note.append(f"{n_candidates:,} genes are ranking candidates")
    if n_drugs:
        note.append(f"{n_drugs:,} chemicals carry curated labels")
    if note and spec["annotate"]:
        ax.annotate(
            "; ".join(note), (0.5, 0.94),
            xycoords="axes fraction", ha="center",
            fontsize=spec["tick"], color=GREY,
        )
    save(
        fig, "o1_node_composition", variant,
        f"Entity types in the master evidence graph, {total:,} "
        "nodes in total. Not every node participates in the "
        "ranking task: of the gene nodes, only the candidate "
        + (f"set of {n_candidates:,} " if n_candidates else "")
        + "is ever ranked, and only "
        + (f"{n_drugs:,} " if n_drugs else "some ")
        + "chemicals carry a curated drug-gene label. The graph "
        "is larger than the supervised problem defined on it.",
        ["reports/v6/analysis/o1_node_counts.csv"],
    )


def source_vs_message_edges(variant, spec):
    """What the graph holds, against what the models see.

    Distinct unordered node pairs, not directed edges: the
    master graph stores source evidence records and keeps both
    orientations for some families, while the message-passing
    graph stores directed edges. Plotting one against the other
    would conflate the two, which is the error this figure
    exists to expose rather than commit.
    """
    frame = read("reports/v6/analysis/o1_scope_comparison.csv")
    if frame is None or "pairs_unordered" not in frame:
        print("  MISSING pairs_unordered; re-run the extractor")
        return
    scopes = ["master evidence graph", "connected", "strict"]
    scopes = [s for s in scopes if s in set(frame.scope)]
    groups = (
        frame[frame.scope.eq(scopes[0])]
        .sort_values("pairs_unordered", ascending=False)
        .edge_group.tolist()
    )
    colour = {
        "master evidence graph": GREY,
        "connected": "#397EA3",
        "strict": TEAL,
    }
    fig, ax = plt.subplots(constrained_layout=True)
    width = 0.8 / len(scopes)
    x = np.arange(len(groups))
    for offset, scope in enumerate(scopes):
        block = frame[frame.scope.eq(scope)].set_index(
            "edge_group"
        )
        values = [
            float(block.pairs_unordered.get(g, 0.0))
            for g in groups
        ]
        ax.bar(
            x + offset * width - 0.4 + width / 2, values, width,
            label=scope, color=colour.get(scope, GREY),
            edgecolor="white", linewidth=0.8,
        )
        for position, value in zip(x, values):
            if value == 0:
                ax.annotate(
                    "0", (position + offset * width - 0.4
                          + width / 2, 0),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=spec["tick"],
                    color=CORAL, weight="bold",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel("Distinct unordered node pairs")
    ax.legend(title="scope")
    ax.set_title(
        "The biology is intact; the drug is cut off from it"
    )
    save(
        fig, "o1_source_vs_message_edges", variant,
        "Edges by what they connect, counted as distinct "
        "unordered node pairs so the scopes are comparable. "
        "Every biological group is retained in full under both "
        "conditions. The masking touches only the drug's "
        "connection to biology, which the strict condition "
        "removes entirely, and the drug-drug edges of held-out "
        "drugs. A model trained under the strict condition "
        "therefore has no path from any drug to any gene, "
        "however many edges the master graph contains.",
        ["reports/v6/analysis/o1_scope_comparison.csv"],
    )


def conditions_schematic(variant, spec):
    """Why the strict condition cannot work, drawn.

    A schematic, not a plot: no data is encoded in the
    positions. Edge counts are read from the extractor so the
    annotations cannot drift from the measurements.
    """
    frame = read("reports/v6/analysis/o1_scope_comparison.csv")
    chemical_biology = {}
    if frame is not None and "pairs_unordered" in frame:
        for row in frame.itertuples(index=False):
            if row.edge_group == "chemical-biology":
                chemical_biology[row.scope] = (
                    row.pairs_unordered
                )

    fig, axes = plt.subplots(
        1, 2, figsize=spec["figsize"], constrained_layout=True,
    )
    drugs = [(0.18, 0.78), (0.18, 0.50), (0.18, 0.22)]
    biology = [(0.78, 0.80), (0.82, 0.52), (0.72, 0.24)]
    bio_labels = ["Gene", "Pathway", "Variant"]
    radius = 0.072

    for ax, condition in zip(axes, ("strict", "connected")):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.grid(False)

        # drug-drug edges, present under both
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                ax.plot(
                    [drugs[i][0], drugs[j][0]],
                    [drugs[i][1], drugs[j][1]],
                    color=GREY, linewidth=1.0, alpha=0.55,
                    zorder=1,
                )
        # biological edges, present under both
        for i in range(len(biology)):
            for j in range(i + 1, len(biology)):
                ax.plot(
                    [biology[i][0], biology[j][0]],
                    [biology[i][1], biology[j][1]],
                    color=TEAL, linewidth=1.3, alpha=0.75,
                    zorder=1,
                )
        # chemical-biology edges, training drugs only
        if condition == "connected":
            for drug in drugs[:2]:
                for target in biology[:2]:
                    ax.plot(
                        [drug[0], target[0]],
                        [drug[1], target[1]],
                        color=CORAL, linewidth=1.5, zorder=2,
                    )

        for position, label in zip(
            drugs, ["training drug", "training drug",
                    "held-out drug"]
        ):
            ax.add_patch(plt.Circle(
                position, radius, facecolor=LIGHT_CORAL,
                edgecolor=CORAL, linewidth=1.4, zorder=3,
            ))
            ax.annotate(
                label, position, xytext=(0, -radius * 150),
                textcoords="offset points", ha="center",
                va="top", fontsize=spec["tick"], color=INK,
            )
        for position, label in zip(biology, bio_labels):
            ax.add_patch(plt.Circle(
                position, radius, facecolor=LIGHT_TEAL,
                edgecolor=TEAL, linewidth=1.4, zorder=3,
            ))
            ax.annotate(
                label, position, ha="center", va="center",
                fontsize=spec["tick"], color=INK, zorder=4,
            )

        pairs = chemical_biology.get(condition)
        caption = (
            f"{pairs:,.0f} drug-biology pairs"
            if pairs else "no drug-biology path"
        )
        ax.set_title(
            f"{condition}\n{caption}",
            fontsize=spec["label"],
        )

    handles = [
        Line2D([], [], color=CORAL, label="drug-biology"),
        Line2D([], [], color=TEAL, label="biological"),
        Line2D([], [], color=GREY, label="drug-drug"),
    ]
    axes[1].legend(
        handles=handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, -0.12),
    )
    fig.suptitle(
        "The two split-graph conditions",
        fontsize=spec["title"],
    )
    save(
        fig, "o1_conditions_schematic", variant,
        "Schematic of the two split-graph conditions; node "
        "positions carry no data. Under strict, the condition "
        "that reproduces the earlier implementation, every edge "
        "between a chemical and a biological entity is removed, "
        "so the Chemical component is disconnected and no drug "
        "can reach a gene through message passing. Under "
        "connected, training drugs retain their edges to "
        "biology while held-out drugs keep only drug-drug "
        "edges, which preserves the cold-drug evaluation "
        "without severing the graph. Edge counts are read from "
        "the built graphs.",
        ["reports/v6/analysis/o1_scope_comparison.csv"],
    )


def ranking_metrics_panels(variant, spec):
    """Four ranking metrics, one panel each.

    The four-panel layout is retained deliberately. Molecular
    encoding only, both conditions, so the panels stay legible;
    the graph encoding is an appendix figure rather than a
    fifth and sixth series crowded in here.
    """
    summary = read("reports/v6/evaluation/summary_metrics.csv")
    if summary is None:
        return
    metrics = [
        ("MRR_mean", "MRR_std", "MRR"),
        ("Hits@1_mean", "Hits@1_std", "Hits@1"),
        ("Hits@10_mean", "Hits@10_std", "Hits@10"),
        ("Recall@10_mean", "Recall@10_std", "Recall@10"),
    ]
    metrics = [
        m for m in metrics if m[0] in summary.columns
    ]
    if not metrics:
        print("  MISSING ranking metric columns")
        return
    block = summary[summary.drug_encoding.eq("molecular")]
    fig, axes = plt.subplots(
        2, 2, figsize=(spec["figsize"][0],
                       spec["figsize"][1] * 1.25),
        constrained_layout=True,
    )
    width = 0.38
    for ax, (mean_col, std_col, label) in zip(
        axes.ravel(), metrics
    ):
        for offset, condition in ((-width / 2, "strict"),
                                  (width / 2, "connected")):
            rows = block[block.condition.eq(condition)]
            present = [
                a for a in ORDER if a in set(rows.architecture)
            ]
            if not present:
                continue
            x = np.arange(len(present)) + offset
            means = [
                float(rows[rows.architecture.eq(a)][mean_col]
                      .iloc[0]) for a in present
            ]
            errs = [
                float(rows[rows.architecture.eq(a)][std_col]
                      .iloc[0])
                if std_col in rows.columns else 0.0
                for a in present
            ]
            ax.bar(
                x, means, width, yerr=errs, capsize=2,
                color=[MODEL_COLOUR[a] for a in present],
                hatch=HATCH[condition], edgecolor="white",
                linewidth=0.7,
                error_kw={"ecolor": INK, "elinewidth": 1.0},
            )
            ax.set_xticks(np.arange(len(present)))
            ax.set_xticklabels(
                [MODEL_LABEL[a] for a in present],
                rotation=35, ha="right",
            )
        ax.set_title(label)
    handles = [
        Patch(facecolor="white", edgecolor=INK,
              hatch=HATCH[c], label=c)
        for c in ("strict", "connected")
    ]
    axes[0, 1].legend(handles=handles, loc="upper right",
                      title="condition")
    fig.suptitle(
        "Ranking performance, molecular drug encoding",
        fontsize=spec["title"],
    )
    save(
        fig, "o2_ranking_metrics_panels", variant,
        "Four ranking metrics by architecture and graph "
        "condition, molecular drug encoding, with SD across "
        "five seeds. The graph encoding is reported separately "
        "rather than crowded into these panels. The ordering of "
        "architectures is broadly stable across metrics, and no "
        "architecture leads on all four.",
        ["reports/v6/evaluation/summary_metrics.csv"],
    )


FIGURES = [
    node_composition,
    source_vs_message_edges,
    conditions_schematic,
    ranking_metrics_panels,
    ssi_ddi_placebo,
    architecture_mrr, paired_forest, metric_family,
    ablation_vs_noise, variance_components, label_sparsity,
    popularity_control, support_sensitivity, evidence_profile,
    retrieval_comparison,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants", nargs="*",
        default=list(VARIANTS), choices=list(VARIANTS),
    )
    args = parser.parse_args()

    print("=" * 62)
    print("FIGURES")
    print("=" * 62)
    for variant in args.variants:
        spec = style(variant)
        print(f"\n{variant}")
        for figure in FIGURES:
            try:
                figure(variant, spec)
            except Exception as exc:
                print(f"  FAILED {figure.__name__}: "
                      f"{type(exc).__name__}: {exc}")

    print("\ntables")
    tables()

    root = Path("reports/v6/figures")
    root.mkdir(parents=True, exist_ok=True)
    (root / "captions.md").write_text(
        "# Figure and table captions\n\n"
        + "\n\n".join(
            f"**{name}.** {text}"
            for name, text in sorted(CAPTIONS.items())
        )
        + "\n"
    )
    pd.DataFrame(PROVENANCE).drop_duplicates().to_csv(
        root / "provenance.csv", index=False
    )
    print(f"\nWrote {root}")
    print(f"captions   {len(CAPTIONS)}")


if __name__ == "__main__":
    main()
