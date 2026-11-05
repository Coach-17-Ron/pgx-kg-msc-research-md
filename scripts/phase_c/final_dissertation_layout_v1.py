from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from textwrap import wrap
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# FINAL DISSERTATION FIGURE AND TABLE LAYOUT
# Uses existing experimental results only.
# No model training. No modification of original outputs.
# ============================================================

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "dissertation_publication_final_v1"
MAIN = OUT / "main_figures"
APP = OUT / "appendix_figures"
TAB = OUT / "tables"

for p in (MAIN, APP, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]
MODELS = ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
METRICS = ["MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10"]

C = {
    "MLP": "#7A858B",
    "GCN": "#13262F",
    "GraphSAGE": "#397EA3",
    "RGCN": "#1F7A70",
    "RGAT": "#A8432B",
    "HGT": "#8B6BA8",
}
ENTITY = {
    "Chemical": "#13262F",
    "Disease": "#397EA3",
    "Gene": "#1F7A70",
    "Haplotype": "#8B6BA8",
    "Pathway": "#A8432B",
    "Variant": "#7A858B",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

MANIFEST = []

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required input missing: {path}")
    return pd.read_csv(path)

def record(name, source, scope):
    MANIFEST.append({
        "Output": name,
        "Source": str(source),
        "Scope": scope
    })

def save(fig, stem, scope="See associated source table"):
    # Standard publication formats.
    for ext in ("png", "pdf", "svg"):
        path = MAIN / f"{stem}.{ext}"
        fig.savefig(
            path,
            dpi=400 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=.25
        )
        record(path.name, "Generated from source tables", scope)
    plt.close(fig)
    print("FIGURE:", stem, flush=True)

def copy_figure(directory, stem, new_name, scope, dest=MAIN):
    for ext in ("png", "pdf", "svg"):
        src = ROOT / directory / f"{stem}.{ext}"
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = dest / f"{new_name}.{ext}"
        shutil.copy2(src, dst)
        record(dst.name, src, scope)
    print("COPIED:", new_name, flush=True)

def save_table(df, name, index=False):
    path = TAB / f"{name}.csv"
    df.to_csv(path, index=index)
    record(path.name, "Source-derived", "Supporting table")
    print("TABLE:", name, flush=True)

def letter(ax, text):
    ax.text(
        -.10, 1.06, text,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="bottom"
    )

def grid(ax, direction="x"):
    ax.grid(
        axis=direction,
        color="#C7CDD1",
        linestyle="--",
        alpha=.48,
        linewidth=.65
    )
    ax.set_axisbelow(True)

def spread(values, gap=.0032):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    shifted = sorted_values.copy()

    for i in range(1, len(shifted)):
        shifted[i] = max(
            shifted[i],
            shifted[i-1] + gap
        )

    shifted -= shifted.mean() - sorted_values.mean()

    out = np.empty_like(shifted)
    out[order] = shifted
    return out

# ============================================================
# VALIDATE ORIGINAL SOURCE DATA
# ============================================================

test = read_csv(
    ROOT / "final_test_evaluation_v1/per_seed_metrics.csv"
)

assert len(test) == 30
assert set(test["model"]) == set(MODELS)
assert set(test["seed"]) == set(SEEDS)
assert not test.duplicated(["model", "seed"]).any()

for metric in METRICS:
    assert metric in test.columns, f"Missing metric: {metric}"
    assert test[metric].between(0, 1).all()

summary = read_csv(
    ROOT / "panel_figures_v1/tables/"
    "O2_Heldout_Performance_Summary.csv"
).set_index("Model").loc[MODELS]

# Reconcile summary with actual test records.
for model in MODELS:
    subset = test[test.model == model]
    for metric in METRICS:
        m = subset[metric].mean()
        sd = subset[metric].std(ddof=1)
        assert np.isclose(
            m, summary.loc[model, f"{metric}_Mean"],
            atol=1e-9
        ), f"Mean mismatch: {model}, {metric}"
        assert np.isclose(
            sd, summary.loc[model, f"{metric}_SD"],
            atol=1e-9
        ), f"SD mismatch: {model}, {metric}"

print("PASS: All five test metrics match source data")

# ============================================================
# FIGURE 4.1: KNOWLEDGE GRAPH OVERVIEW
# ============================================================

nodes = read_csv(
    ROOT / "objective1_4_evidence_v1/tables/"
    "O1_Node_Counts_By_Seed.csv"
)
graph_stats = read_csv(
    ROOT / "objective1_4_evidence_v1/tables/"
    "O1_Graph_Statistics_Verified.csv"
)

assert set(graph_stats.Seed) == set(SEEDS)
assert graph_stats["Nodes"].eq(12427).all()
assert graph_stats["Nonempty typed relations"].eq(22).all()

node17 = nodes[nodes.Seed == 17].sort_values("Nodes")
assert node17["Nodes"].sum() == 12427

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5.5),
    layout="constrained"
)

ax = axes[0]
letter(ax, "A")

bars = ax.barh(
    node17["Entity"],
    node17["Nodes"],
    color=[
        ENTITY.get(x, "#7A858B")
        for x in node17["Entity"]
    ],
    height=.7
)

ax.set_xlim(0, node17["Nodes"].max() * 1.24)
ax.set_title("Knowledge graph node composition")
ax.set_xlabel("Number of nodes")
grid(ax)

for b in bars:
    ax.text(
        b.get_width() + 65,
        b.get_y() + b.get_height()/2,
        f"{b.get_width():,.0f}",
        va="center",
        fontsize=9
    )

ax = axes[1]
letter(ax, "B")

g = graph_stats.set_index("Seed").loc[SEEDS]
values = g["Directed edges"].values
x = np.arange(5)

bars = ax.bar(
    x, values,
    width=.62,
    color=C["RGCN"]
)

ax.set_xticks(x, [str(s) for s in SEEDS])
ax.set_ylim(0, values.max()*1.19)
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Directed edges")
ax.set_title("Message-passing graph views")
grid(ax, "y")

for b in bars:
    ax.text(
        b.get_x() + b.get_width()/2,
        b.get_height() + values.max()*.018,
        f"{b.get_height():,.0f}",
        ha="center",
        fontsize=9
    )

save(fig, "Figure_4_01_KG_Overview",
     "Five graph views; node composition shown for seed 17")

# ============================================================
# FIGURE 4.2: RELATION COMPOSITION, READABLE LABELS
# ============================================================

rel = read_csv(
    ROOT / "objective1_4_evidence_v1/tables/"
    "O1_Relation_Counts_Across_Five_Views.csv"
)

assert "Typed relation" in rel.columns
assert len(rel) == 22

rel = rel.sort_values("Typed relation")
counts = rel[[str(s) for s in SEEDS]].astype(float).to_numpy()

labels = []
for s in rel["Typed relation"]:
    labels.append("\n".join(wrap(str(s), width=43)))

fig_height = max(12, len(rel)*.62)
fig, ax = plt.subplots(
    figsize=(14, fig_height),
    layout="constrained"
)

from matplotlib.colors import LogNorm

positive = counts[counts > 0]
assert len(positive)

masked = np.ma.masked_where(counts <= 0, counts)

im = ax.imshow(
    masked,
    aspect="auto",
    cmap="YlGnBu",
    norm=LogNorm(
        vmin=max(1, positive.min()),
        vmax=max(positive.max(), positive.min()*1.001)
    )
)

ax.set_xticks(
    range(5),
    [str(s) for s in SEEDS]
)
ax.set_yticks(
    range(len(labels)),
    labels,
    fontsize=9.5
)

ax.set_xlabel("Drug-disjoint split seed")
ax.set_title(
    "Directed edge counts across 22 typed relations",
    pad=16
)

cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.025)
cb.set_label("Directed edges (log scale)")

save(fig, "Figure_4_02_Relation_Heatmap",
     "All five drug-disjoint graph views")

# ============================================================
# FIGURE 4.3: VALIDATION–TEST LINE PLOT
# ============================================================

validation = summary["Validation_MRR_Mean"].to_numpy(float)
test_mrr = summary["MRR_Mean"].to_numpy(float)

left_y = spread(validation, gap=.00325)
right_y = spread(test_mrr, gap=.00325)

fig, ax = plt.subplots(figsize=(12.8, 6.8))

for i, model in enumerate(MODELS):
    color = C[model]

    ax.plot(
        [0, 1],
        [validation[i], test_mrr[i]],
        color=color,
        lw=2,
        marker="o",
        markersize=7,
        zorder=3
    )

    # Left gutter, outside plotted model lines.
    ax.annotate(
        f"{validation[i]:.4f}",
        xy=(0, validation[i]),
        xytext=(-.25, left_y[i]),
        textcoords="data",
        color=color,
        fontsize=9,
        fontweight="bold",
        ha="right",
        va="center",
        arrowprops=dict(
            arrowstyle="-",
            color=color,
            lw=.85,
            alpha=.75
        ),
        annotation_clip=False
    )

    # Right gutter, outside plotted model lines.
    ax.annotate(
        f"{test_mrr[i]:.4f}",
        xy=(1, test_mrr[i]),
        xytext=(1.25, right_y[i]),
        textcoords="data",
        color=color,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="-",
            color=color,
            lw=.85,
            alpha=.75
        ),
        annotation_clip=False
    )

all_y = np.r_[validation, test_mrr, left_y, right_y]

ax.set_xlim(-.58, 1.58)
ax.set_ylim(all_y.min()-.011, all_y.max()+.011)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Validation", "Held-out test"])
ax.set_ylabel("Mean reciprocal rank")
ax.set_title(
    "Validation and held-out test MRR\n"
    "Mean across five drug-disjoint splits",
    pad=18
)
grid(ax, "y")

handles = [
    Line2D([0], [0], color=C[m], lw=2.4, marker="o", label=m)
    for m in MODELS
]

ax.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(.5, -.12),
    ncol=6,
    frameon=False
)

fig.subplots_adjust(
    left=.11,
    right=.89,
    top=.86,
    bottom=.21
)

save(fig, "Figure_4_03_Validation_Test_MRR",
     "Five-seed aggregated validation and held-out test MRR")

# ============================================================
# SPLIT THE FIVE-METRIC PERFORMANCE PANEL
# ============================================================

def metric_panel(ax, metric, letter_name):
    letter(ax, letter_name)

    mean = summary[f"{metric}_Mean"].to_numpy(float)
    sd = summary[f"{metric}_SD"].to_numpy(float)
    y = np.arange(len(MODELS))

    ax.barh(
        y, mean,
        xerr=sd,
        color=[C[m] for m in MODELS],
        height=.66,
        capsize=3.5,
        error_kw={
            "ecolor": "#303A40",
            "lw": 1.0
        }
    )

    ax.set_yticks(y)
    ax.set_yticklabels(MODELS)
    ax.invert_yaxis()

    # Reserve space for SD whiskers AND numerical labels.
    upper = max(mean + sd)
    xmax = max(.06, upper * 1.30)
    ax.set_xlim(0, xmax)

    ax.set_title(metric, pad=13)
    ax.set_xlabel("Held-out test score")
    grid(ax)

    for yi, (m, s) in enumerate(zip(mean, sd)):
        x_text = m + s + xmax*.025
        ax.text(
            x_text, yi,
            f"{m:.3f}",
            va="center",
            ha="left",
            fontsize=9
        )

# Figure 4.4A: MRR and early ranking.
fig, axes = plt.subplots(
    1, 3,
    figsize=(17.5, 5.6),
    layout="constrained"
)

for ax, metric, label in zip(
    axes,
    ["MRR", "Hits@1", "Hits@5"],
    ["A", "B", "C"]
):
    metric_panel(ax, metric, label)

save(fig, "Figure_4_04A_MRR_Hits1_Hits5",
     "Held-out test mean ± SD over five seeds")

# Figure 4.4B: Top-ten and split variation.
fig, axes = plt.subplots(
    1, 3,
    figsize=(17.5, 5.6),
    layout="constrained"
)

metric_panel(axes[0], "Hits@10", "A")
metric_panel(axes[1], "Recall@10", "B")

ax = axes[2]
letter(ax, "C")

for model in MODELS:
    sub = test[test.model == model].set_index("seed").loc[SEEDS]
    ax.plot(
        range(5),
        sub["MRR"].values,
        color=C[model],
        marker="o",
        linewidth=1.8,
        markersize=5,
        label=model
    )

ax.set_xticks(range(5), [str(s) for s in SEEDS])
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Held-out test MRR")
ax.set_title("Split-level MRR variability", pad=13)
ax.set_ylim(.27, .43)
grid(ax, "y")

ax.legend(
    loc="upper center",
    bbox_to_anchor=(.5, -.19),
    ncol=3,
    frameon=False,
    fontsize=9
)

save(fig, "Figure_4_04B_Top10_and_Seed_Variation",
     "Held-out test mean ± SD and per-seed MRR")

# ============================================================
# PRESERVE VERIFIED OBJECTIVE 3 FIGURES
# ============================================================

copy_figure(
    "objective3_final_evidence_v1/figures",
    "O3_Graph_vs_No_Graph_Five_Seeds",
    "Figure_4_05_Graph_Contribution",
    "Five seeds; validation; full minus no-graph"
)

copy_figure(
    "publication_panels_v3/figures",
    "O3_RGCN_Source_Ablations",
    "Figure_4_06_RGCN_Source_Ablations",
    "Five seeds; validation; source ablations"
)

copy_figure(
    "objective3_final_evidence_v1/figures",
    "O3_RGCN_Associated_Only_Five_Seeds",
    "Figure_4_07_Associated_Only_ClinPGx",
    "Five-seed validation evidence-filtering comparison"
)

copy_figure(
    "objective3_final_evidence_v1/figures",
    "O3_RGCN_Molecular_Reliance_Seed17",
    "Figure_4_08_Molecular_Reliance_Seed17",
    "Seed 17; post-training input-group perturbation"
)

# ============================================================
# OBJECTIVE 4: GENE-CENTRED BIOLOGICAL CONTEXT
# ============================================================

evidence_counts = read_csv(
    ROOT / "objective1_4_evidence_v1/tables/"
    "O4_Evidence_Counts_By_Source.csv"
)

assert len(evidence_counts) == 3

fig, ax = plt.subplots(
    figsize=(11.5, 5.4),
    layout="constrained"
)

cases = evidence_counts["Case"].tolist()
y = np.arange(len(cases))
left = np.zeros(len(cases))

source_colors = {
    "ClinPGx": "#1F7A70",
    "Reactome": "#8B6BA8",
    "STRING": "#397EA3"
}

for source in ("ClinPGx", "Reactome", "STRING"):
    values = evidence_counts[source].to_numpy(float)

    ax.barh(
        y, values,
        left=left,
        height=.6,
        color=source_colors[source],
        label=source
    )
    left += values

ax.set_yticks(y, cases)
ax.invert_yaxis()
ax.set_xlim(0, left.max()*1.22)
ax.set_xlabel("Incident gene-centred graph edges")
ax.set_title("Biological context of selected pharmacogenomic genes")
grid(ax)

for yi, total in enumerate(left):
    ax.text(
        total+1.3,
        yi,
        f"{int(total)}",
        va="center",
        fontsize=9
    )

ax.legend(
    loc="upper center",
    bbox_to_anchor=(.5, -.16),
    ncol=3,
    frameon=False
)

save(fig, "Figure_4_09_Gene_Centred_Context",
     "Three selected cases; graph evidence, not independent validation")

# ============================================================
# OBJECTIVE 4: BIOLOGICAL EVIDENCE ASSESSMENT TABLE
# ============================================================

overlap = read_csv(
    ROOT / "objective4_publication_overlap_v1.csv"
)

assert len(overlap) == 3

assessment = {
    ("Ketanserin", "ABCB1"): (
        "Drug disposition / exposure",
        "Indirect transporter-based plausibility",
        "No drug-specific genotype effect established",
        "No overlap for selected PMID in audited incident edges"
    ),
    ("Quinapril", "ACE"): (
        "Vascular or treatment response",
        "Published drug-specific pharmacogenetic investigation",
        "Clinical actionability not established by this analysis",
        "No overlap for selected PMID in audited incident edges"
    ),
    ("Iloperidone", "EPM2A"): (
        "Antipsychotic response / disease context",
        "Indirect biological context with publication overlap",
        "Not independently validated",
        "Selected PMID already represented in audited edges"
    )
}

evidence_rows = []

for _, r in overlap.iterrows():
    key = (str(r["drug"]), str(r["gene"]))
    if key not in assessment:
        raise ValueError(f"Unexpected case: {key}")

    phenotype, category, conclusion, limitation = assessment[key]

    evidence_rows.append({
        "Drug": key[0],
        "Gene": key[1],
        "Phenotype context": phenotype,
        "Evidence assessment": category,
        "Interpretation": conclusion,
        "Selected PMID": int(r["literature_pmid"]),
        "Incident ClinPGx edges": int(
            r["incident_clinpgx_edges"]
        ),
        "Edges containing selected PMID": int(
            r["edges_containing_pmid"]
        ),
        "Publication overlap": bool(
            r["publication_overlap_detected"]
        ),
        "Limitation": limitation
    })

evidence_table = pd.DataFrame(evidence_rows)

save_table(
    evidence_table,
    "Table_O4_Biological_Evidence_Assessment"
)

# ============================================================
# APPENDICES
# ============================================================

copy_figure(
    "publication_panels_v3/figures",
    "O3_Molecular_Case_Studies_Seed17",
    "Appendix_A_Molecular_Case_Studies_Seed17",
    "Three selected validation case studies; seed 17",
    dest=APP
)

copy_figure(
    "publication_panels_v3/figures",
    "O4_Publication_Overlap_Audit",
    "Appendix_B_Publication_Overlap",
    "Selected PMID overlap audit; not independent validation",
    dest=APP
)

# ============================================================
# ORGANISE SUPPORTING TABLES WITH CORRECT OBJECTIVES
# ============================================================

table_sources = [
    (
        "O1",
        ROOT / "objective1_4_evidence_v1/tables",
        [
            "O1_Node_Counts_By_Seed.csv",
            "O1_Complete_Relation_Inventory.csv",
            "O1_Relation_Counts_Across_Five_Views.csv",
            "O1_Graph_Statistics_Verified.csv",
        ]
    ),
    (
        "O2",
        ROOT / "dissertation_outputs_final_v1/tables",
        [
            "O2_Table5_Validation_Test_Comparison.csv",
        ]
    ),
    (
        "O3",
        ROOT / "objective3_final_evidence_v1/tables",
        [
            "Graph_Effect_Five_Seeds.csv",
            "Graph_Effect_Mean_SD.csv",
            "RGCN_Associated_Only_Per_Seed.csv",
            "RGCN_Associated_Only_Summary.csv",
            "RGCN_Molecular_Reliance_Source_Verified.csv",
        ]
    ),
    (
        "O3",
        ROOT / "panel_figures_v1/tables",
        [
            "O3_RGCN_Source_Ablation_Per_Seed.csv",
            "O3_Molecular_Perturbations_Seed17_Cases.csv",
        ]
    ),
    (
        "O4",
        ROOT / "objective1_4_evidence_v1/tables",
        [
            "O4_Original_Publication_Overlap.csv",
            "O4_Original_Gene_Centred_Evidence.csv",
            "O4_Evidence_Counts_By_Source.csv",
            "O4_Original_Phenotype_Evidence_Records.csv",
        ]
    ),
]

for prefix, folder, filenames in table_sources:
    for filename in filenames:
        src = folder / filename
        if not src.is_file():
            raise FileNotFoundError(src)

        dst = TAB / f"{prefix}_{filename}"
        shutil.copy2(src, dst)
        record(dst.name, src, "Original supporting table")

# Complete test data and a concise five-metric summary.
save_table(
    test.sort_values(["model", "seed"]),
    "Table_O2_Heldout_Per_Seed"
)

performance_rows = []

for model in MODELS:
    row = {"Model": model}
    for metric in METRICS:
        m = float(summary.loc[model, f"{metric}_Mean"])
        sd = float(summary.loc[model, f"{metric}_SD"])
        row[metric] = f"{m:.4f} ± {sd:.4f}"
    performance_rows.append(row)

save_table(
    pd.DataFrame(performance_rows),
    "Table_O2_Five_Metric_Performance"
)

save_table(
    summary.reset_index(),
    "Table_O2_Numeric_Performance_Mean_SD"
)

save_table(
    pd.DataFrame({
        "Model": MODELS,
        "Validation MRR": validation,
        "Held-out test MRR": test_mrr,
        "Test minus validation": test_mrr-validation
    }),
    "Table_O2_Validation_Test_MRR"
)

# ============================================================
# MANIFEST, CAPTION GUIDE AND ZIP
# ============================================================

manifest = pd.DataFrame(MANIFEST)
manifest.to_csv(OUT / "figure_table_manifest.csv", index=False)

captions = """# Figure and table captions: working guide

Figure 4.1. Composition of the heterogeneous pharmacogenomic
knowledge graph and directed message-passing edge counts across
five drug-disjoint graph views.

Figure 4.2. Directed edge counts for 22 typed relations across five
drug-disjoint graph views. Colour uses a logarithmic scale.

Figure 4.3. Mean validation and held-out test MRR across five
drug-disjoint splits for the six prediction models. Lines link
aggregate model-level means, not paired individual-drug results.

Figure 4.4A. Held-out test MRR, Hits@1 and Hits@5. Bars represent
mean values; error bars represent standard deviations across
five drug-disjoint splits.

Figure 4.4B. Held-out Hits@10, Recall@10 and test MRR across
the five drug-disjoint splits. Error bars represent standard
deviations, not confidence intervals.

Figure 4.5. Effect of graph connectivity on validation MRR
for five GNN architectures across five splits. Positive values
indicate better performance with graph connectivity.

Figure 4.6. Paired source-ablation effects on RGCN validation
MRR across five drug-disjoint splits.

Figure 4.7. Effect of retaining associated-only ClinPGx evidence
on RGCN validation MRR across five splits.

Figure 4.8. Post-training sensitivity of RGCN predictions to
molecular fingerprints and descriptors in seed 17. These are
input perturbations, not retrained ablations.

Figure 4.9. Gene-centred graph relationships supporting the
biological contextualisation of three selected case studies.
These counts do not establish independent drug-specific evidence.

Appendix A. Seed-17 molecular perturbation results for three
selected drug–gene predictions across five GNN architectures.

Appendix B. Selected-PMID publication-overlap audit.
Absence of an audited PMID does not prove independent validation.
"""

(OUT / "CAPTION_GUIDE.md").write_text(captions)

notes = {
    "primary_seeds": SEEDS,
    "primary_evaluation": "Drug-disjoint",
    "metric_uncertainty": "Standard deviation across five seeds",
    "special_scopes": {
        "Figure 4.8": "Seed 17 only",
        "Appendix A": "Seed 17 only",
        "Objective 4 evidence": "Contextualisation, not clinical validation"
    },
    "source_verification_limitations": [
        "Biological evidence categories are interpretive summaries "
        "and must be checked against the original cited papers.",
        "Source attribution of graph relations requires original "
        "construction provenance; no automatic attribution made.",
        "Figure visual collisions must be inspected in rendered output."
    ]
}

(OUT / "AUDIT_NOTES.json").write_text(
    json.dumps(notes, indent=2)
)

destination = (
    Path.home() / "MSc_Dissertation_Publication_Final_v1.zip"
)

with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            archive.write(
                path,
                arcname=OUT.name + "/" + str(path.relative_to(OUT))
            )

print("\n" + "="*60)
print("SUCCESS: FINAL LAYOUT GENERATED")
print("="*60)
print("Main PNG figures:", len(list(MAIN.glob("*.png"))))
print("Appendix PNG figures:", len(list(APP.glob("*.png"))))
print("CSV tables:", len(list(TAB.glob("*.csv"))))
print("Output:", OUT)
print("ZIP:", destination)
print("All original experimental outputs preserved.")
