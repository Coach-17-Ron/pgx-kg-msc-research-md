from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path("artifacts/phase_c")
SOURCE = ROOT / "panel_figures_v1" / "tables"
OUT = ROOT / "publication_panels_v2"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]
MODELS = ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
METRICS = ["MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10"]
COLORS = {
    "MLP": "#7A858B", "GCN": "#13262F",
    "GraphSAGE": "#397EA3", "RGCN": "#1F7A70",
    "RGAT": "#A8432B", "HGT": "#8B6BA8"
}
ENTITY_COLORS = {
    "Chemical": "#13262F", "Disease": "#397EA3",
    "Gene": "#1F7A70", "Haplotype": "#8B6BA8",
    "Pathway": "#A8432B", "Variant": "#7A858B"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

def load_table(name):
    p = SOURCE / f"{name}.csv"
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing {p}\nRun generate_panel_figures_v1.py first."
        )
    return pd.read_csv(p)

def mark(ax, letter):
    ax.text(
        -.10, 1.06, letter,
        transform=ax.transAxes,
        fontsize=13, fontweight="bold",
        va="bottom", ha="right"
    )

def finish(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Flag text elements crossing the canvas boundary.
    outer = Bbox.from_bounds(
        0, 0, fig.bbox.width, fig.bbox.height
    )
    problems = []
    for artist in fig.findobj(match=plt.Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        try:
            bb = artist.get_window_extent(renderer)
            if bb.width and bb.height and not outer.contains(
                bb.x0, bb.y0
            ) and (
                bb.x0 < 0 or bb.y0 < 0 or
                bb.x1 > outer.x1 or bb.y1 > outer.y1
            ):
                problems.append(artist.get_text()[:45])
        except (ValueError, AttributeError):
            pass

    if problems:
        print("CHECK TEXT BOUNDS:", name, problems[:8])

    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=400 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=.22
        )
    plt.close(fig)
    print("SAVED:", name, flush=True)

def hbars(ax, means, sds, title, letter, units=""):
    mark(ax, letter)
    y = np.arange(len(MODELS))
    means = np.asarray(means, float)
    sds = np.asarray(sds, float)
    assert np.isfinite(means).all()
    assert np.isfinite(sds).all()
    assert (sds >= 0).all()

    ax.barh(
        y, means, xerr=sds,
        color=[COLORS[m] for m in MODELS],
        height=.65, capsize=3,
        error_kw={"ecolor": "#26333A", "lw": 1}
    )
    ax.set_yticks(y)
    ax.set_yticklabels(MODELS)
    ax.invert_yaxis()
    ax.set_xlim(
        0, max(.06, np.max(means+sds)*1.32)
    )
    ax.set_title(title, pad=12)
    ax.set_xlabel(units or "Score")
    ax.grid(axis="x", alpha=.18, linestyle="--")
    ax.set_axisbelow(True)

    # Values appear beyond error-bar ends, not on top of bars.
    for yi, (mean, sd) in enumerate(zip(means, sds)):
        ax.text(
            mean + sd + .012,
            yi, f"{mean:.3f}",
            ha="left", va="center",
            fontsize=9, color="#26333A"
        )

# -------------------------------------------------
# Figure 1: Knowledge graph overview
# -------------------------------------------------
nodes = load_table("O1_Node_Counts")
edges = load_table("O1_Graph_Size_Across_Seeds")

assert nodes["Count"].sum() == 12427
assert set(edges["Seed"].astype(int)) == set(SEEDS)

fig, axes = plt.subplots(
    1, 2, figsize=(14.2, 5.5),
    gridspec_kw={"width_ratios": [1.15, 1]},
    layout="constrained"
)

ax = axes[0]
mark(ax, "A")
nodes = nodes.sort_values("Count")
bars = ax.barh(
    nodes["Entity type"], nodes["Count"],
    color=[ENTITY_COLORS[x] for x in nodes["Entity type"]]
)
ax.set_xlim(0, nodes["Count"].max()*1.25)
ax.set_title("Node composition")
ax.set_xlabel("Number of nodes")
for b in bars:
    ax.text(
        b.get_width()+75,
        b.get_y()+b.get_height()/2,
        f"{b.get_width():,.0f}",
        va="center", fontsize=10
    )
ax.grid(axis="x", alpha=.2)
ax.set_axisbelow(True)

ax = axes[1]
mark(ax, "B")
edges = edges.sort_values("Seed")
x = np.arange(len(edges))
ax.plot(
    x, edges["Directed edges"],
    color=COLORS["RGCN"], lw=2.2,
    marker="o", markersize=8
)
ax.set_xticks(x)
ax.set_xticklabels(edges["Seed"].astype(str))
ax.set_ylim(
    edges["Directed edges"].min()-3500,
    edges["Directed edges"].max()+3500
)
ax.set_title("Message-passing edges across graph views")
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Directed edges")
ax.grid(axis="y", alpha=.2)
for xi, count in zip(x, edges["Directed edges"]):
    ax.annotate(
        f"{count:,}", (xi, count),
        xytext=(0, 11), textcoords="offset points",
        ha="center", fontsize=9
    )

finish(fig, "O1_Knowledge_Graph_Overview")

# -------------------------------------------------
# Figure 2: Five evaluation metrics + seed variation
# -------------------------------------------------
summary = load_table("O2_Heldout_Performance_Summary")
summary = summary.set_index("Model").loc[MODELS]
test = pd.read_csv(
    ROOT / "final_test_evaluation_v1/per_seed_metrics.csv"
)

assert len(test) == 30
assert not test.duplicated(["model", "seed"]).any()
assert set(test["seed"]) == set(SEEDS)
assert set(test["model"]) == set(MODELS)

fig, axes = plt.subplots(
    2, 3, figsize=(17.5, 10.8),
    layout="constrained"
)
axes = axes.ravel()

for i, metric in enumerate(METRICS):
    hbars(
        axes[i],
        summary[f"{metric}_Mean"].values,
        summary[f"{metric}_SD"].values,
        f"Held-out test {metric}",
        "ABCDEF"[i],
        metric
    )

ax = axes[5]
mark(ax, "F")
for model in MODELS:
    group = test[test.model == model].copy()
    group["seed_order"] = group["seed"].map(
        {s:i for i,s in enumerate(SEEDS)}
    )
    group = group.sort_values("seed_order")
    ax.plot(
        np.arange(len(SEEDS)),
        group["MRR"].values,
        marker="o", markersize=5,
        lw=1.8, color=COLORS[model],
        label=model
    )
ax.set_xticks(range(len(SEEDS)))
ax.set_xticklabels([str(s) for s in SEEDS])
ax.set_title("MRR variability across drug-disjoint splits")
ax.set_xlabel("Split seed")
ax.set_ylabel("Held-out test MRR")
ax.set_ylim(0.25, 0.45)
ax.grid(axis="y", alpha=.2)
ax.legend(
    loc="upper center", bbox_to_anchor=(.5, -.19),
    ncol=3, frameon=False, fontsize=9
)
finish(fig, "O2_Five_Metrics_and_Seed_Variation")

# -------------------------------------------------
# Figure 3: Five-seed retrained RGCN source ablations
# -------------------------------------------------
ab = load_table("O3_RGCN_Source_Ablation_Per_Seed")
assert len(ab) == 15
assert set(ab["Seed"]) == set(SEEDS)
assert not ab.duplicated(["Seed", "Condition"]).any()

ab_summary = (
    ab.groupby("Condition")["Delta_MRR"]
    .agg(["mean", "std"])
    .reindex([
        "Without ClinPGx",
        "Without STRING",
        "Without Reactome"
    ])
)
ab_summary.to_csv(
    TAB / "O3_Source_Ablations_Verified.csv"
)

fig, axes = plt.subplots(
    1, 2, figsize=(14.5, 5.5),
    layout="constrained"
)

ax = axes[0]
mark(ax, "A")
y = np.arange(len(ab_summary))
ax.axvline(0, color="#59636A", lw=1)
ax.errorbar(
    ab_summary["mean"], y,
    xerr=ab_summary["std"],
    fmt="o", markersize=9, capsize=5,
    lw=1.6, color=COLORS["RGCN"]
)
ax.set_yticks(y)
ax.set_yticklabels(ab_summary.index)
ax.invert_yaxis()
ax.set_title("Paired effect of removing biological sources")
ax.set_xlabel("Validation ΔMRR (ablated minus full)")
ax.grid(axis="x", alpha=.2)

ax = axes[1]
mark(ax, "B")
for condition, group in ab.groupby("Condition"):
    group = group.set_index("Seed").loc[SEEDS]
    ax.plot(
        range(len(SEEDS)), group["Delta_MRR"],
        marker="o", lw=1.8,
        label=condition
    )
ax.axhline(0, color="#59636A", lw=1)
ax.set_xticks(range(len(SEEDS)))
ax.set_xticklabels([str(s) for s in SEEDS])
ax.set_title("Source-ablation effects by split")
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Validation ΔMRR")
ax.grid(axis="y", alpha=.2)
ax.legend(
    loc="upper center", bbox_to_anchor=(.5, -.18),
    ncol=1, frameon=False, fontsize=9
)

finish(fig, "O3_RGCN_Source_Ablations")

# -------------------------------------------------
# Figure 4: Selected seed-17 molecular case studies
# -------------------------------------------------
pert = load_table("O3_Molecular_Perturbations_Seed17_Cases")
GNN = ["GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
cases = [
    "Ketanserin–ABCB1",
    "Quinapril–ACE",
    "Iloperidone–EPM2A",
]

assert len(pert) == 15
assert not pert.duplicated(["Case", "Model"]).any()

fig, axes = plt.subplots(
    1, 3, figsize=(17.5, 5.5),
    layout="constrained"
)

for j, case in enumerate(cases):
    ax = axes[j]
    mark(ax, "ABC"[j])
    d = pert[pert.Case == case].set_index("Model").loc[GNN]
    y = np.arange(len(GNN))
    ax.axvline(0, color="#444444", lw=1)

    a = d["Delta_No_Fingerprints"].to_numpy()
    b = d["Delta_No_Descriptors"].to_numpy()

    ax.barh(
        y-.19, a, height=.35,
        color=COLORS["RGAT"],
        label="Fingerprints masked"
    )
    ax.barh(
        y+.19, b, height=.35,
        color=COLORS["GraphSAGE"],
        label="Descriptors masked"
    )
    ax.set_yticks(y)
    ax.set_yticklabels(GNN)
    ax.invert_yaxis()
    ax.set_title(case, pad=12)
    ax.set_xlabel("Change in gene rank")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)

    span = max(4, np.max(np.abs(np.concatenate([a,b]))))
    ax.set_xlim(
        min(0, float(np.min(np.r_[a,b]))) - span*.13,
        max(0, float(np.max(np.r_[a,b]))) + span*.15
    )

    for yi, (da, db) in enumerate(zip(a,b)):
        for offset, val in [(-.19, da), (.19, db)]:
            if val == 0:
                continue
            ax.text(
                val + (.025*span if val > 0 else -.025*span),
                yi+offset, f"{int(val):+d}",
                ha="left" if val>0 else "right",
                va="center", fontsize=8
            )

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="outside lower center",
    ncol=2, frameon=False
)
finish(fig, "O3_Molecular_Case_Studies_Seed17")

# -------------------------------------------------
# Publication overlap audit; do not claim validation
# -------------------------------------------------
overlap = load_table("O4_Publication_Overlap")
assert len(overlap) == 3
assert (
    overlap["Edges_Citing_Publication"] <=
    overlap["Incident_ClinPGx_Edges"]
).all()

fig, axes = plt.subplots(
    1, 2, figsize=(14.5, 5.2),
    layout="constrained"
)
ax = axes[0]
mark(ax, "A")
y = np.arange(len(overlap))
ax.barh(
    y, overlap["Incident_ClinPGx_Edges"],
    color="#1F7A70", height=.55
)
ax.set_yticks(y)
ax.set_yticklabels(overlap["Case"])
ax.invert_yaxis()
ax.set_xlim(
    0, overlap["Incident_ClinPGx_Edges"].max()*1.3
)
for yi, n in enumerate(overlap["Incident_ClinPGx_Edges"]):
    ax.text(n+2, yi, str(int(n)), va="center")
ax.set_xlabel("Incident ClinPGx edges")
ax.set_title("Gene-centred ClinPGx evidence")
ax.grid(axis="x", alpha=.2)

ax = axes[1]
mark(ax, "B")
ax.barh(
    y, overlap["Edges_Citing_Publication"],
    color="#A8432B", height=.55
)
ax.set_yticks(y)
ax.set_yticklabels(overlap["Case"])
ax.invert_yaxis()
ax.set_xlim(0, 1.4)
ax.set_xticks([0,1])
for yi,n in enumerate(overlap["Edges_Citing_Publication"]):
    ax.text(n+.08, yi, str(int(n)), va="center")
ax.set_title("Publication overlap in audited edges")
ax.set_xlabel("Edges citing selected PMID")
ax.grid(axis="x", alpha=.2)

finish(fig, "O4_Publication_Overlap_Audit")

print("\nCOMPLETE")
print("Figures:", FIG)
print("Verification tables:", TAB)
print("Note: case studies are seed 17 only.")
print("Note: published-study overlap is not independent validation.")
