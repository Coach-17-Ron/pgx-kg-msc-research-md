from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# REFINED PUBLICATION-READY FIGURES
# MSc Pharmacogenomics Project
# ============================================================

OUT = Path("artifacts/phase_c/publication_figures_refined_v1")
FIG = OUT / "figures"
TAB = OUT / "tables"

if OUT.exists():
    raise FileExistsError(
        f"{OUT} already exists. Refusing to overwrite."
    )

FIG.mkdir(parents=True)
TAB.mkdir(parents=True)

# ------------------------------------------------------------
# COLOUR PALETTE
# ------------------------------------------------------------
MODEL_COLORS = {
    "MLP": "#7A858B",
    "GCN": "#13262F",
    "GraphSAGE": "#397EA3",
    "RGCN": "#1F7A70",
    "RGAT": "#A8432B",
    "HGT": "#8B6BA8",
}

ENTITY_COLORS = {
    "Chemical": "#13262F",
    "Disease": "#397EA3",
    "Gene": "#1F7A70",
    "Haplotype": "#8B6BA8",
    "Pathway": "#A8432B",
    "Variant": "#7A858B",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close(fig)

def add_bar_labels(ax, bars, values, errors=None, fmt="{:.3f}", extra_frac=0.015):
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin
    for i, (bar, val) in enumerate(zip(bars, values)):
        err = errors[i] if errors is not None else 0.0
        y = val + err + extra_frac * span
        ax.text(
            bar.get_x() + bar.get_width()/2,
            y,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=11,
            zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.25)
        )

def annotate_line_points(ax, xs, ys, labels, offset=0.003, color="black"):
    for x, y, label in zip(xs, ys, labels):
        ax.text(
            x,
            y + offset,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            color=color,
            zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.2)
        )

# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------
SEEDS = [17, 29, 43, 71, 101]
MODELS = ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
GNN_MODELS = ["GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]

# Objective 1
node_counts = pd.DataFrame({
    "Entity": ["Chemical", "Disease", "Gene", "Haplotype", "Pathway", "Variant"],
    "Count": [1341, 564, 4555, 595, 2092, 3280],
})

edge_counts = pd.DataFrame({
    "Seed": SEEDS,
    "Directed_edges": [183758, 181762, 188462, 184988, 182942],
})

# Objective 2: held-out test summary
test_summary = pd.DataFrame({
    "Model": ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"],
    "MRR_mean": [0.340600, 0.338484, 0.341334, 0.363144, 0.343216, 0.345028],
    "MRR_sd":   [0.016345, 0.020649, 0.038595, 0.028419, 0.008135, 0.023003],
    "Hits1_mean": [0.199127, 0.207637, 0.218163, 0.243606, 0.213931, 0.216081],
    "Hits1_sd":   [0.020090, 0.038535, 0.053314, 0.038687, 0.012670, 0.034770],
    "Hits10_mean": [0.627032, 0.593147, 0.586809, 0.614401, 0.605935, 0.608130],
    "Hits10_sd":   [0.046396, 0.034015, 0.040305, 0.035433, 0.032790, 0.030343],
    "Recall10_mean": [0.409876, 0.388097, 0.393518, 0.405596, 0.392973, 0.394672],
    "Recall10_sd":   [0.028089, 0.019516, 0.031065, 0.025459, 0.021369, 0.010385],
})

# Validation MRR means used for comparison figure
validation_mrr = {
    "MLP": 0.3806,
    "GCN": 0.3818,
    "GraphSAGE": 0.3775,
    "RGCN": 0.3804,
    "RGAT": 0.3793,
    "HGT": 0.3764,
}

# Seed-wise held-out MRR
test_mrr_by_seed = {
    "MLP":       [0.3327, 0.3292, 0.3251, 0.3618, 0.3542],
    "GCN":       [0.3150, 0.3463, 0.3264, 0.3356, 0.3691],
    "GraphSAGE": [0.3116, 0.3649, 0.3241, 0.3086, 0.3974],
    "RGCN":      [0.3350, 0.3682, 0.3340, 0.3793, 0.3992],
    "RGAT":      [0.3381, 0.3426, 0.3522, 0.3328, 0.3503],
    "HGT":       [0.3336, 0.3802, 0.3210, 0.3360, 0.3544],
}

# Objective 3: graph/source ablations
rgcn_source_ablation = pd.DataFrame({
    "Condition": ["Full graph", "Without ClinPGx", "Without STRING", "Without Reactome"],
    "Delta_MRR": [0.0000, 0.0024, -0.0015, -0.0066],
    "Paired_SD": [0.0000, 0.0215, 0.0086, 0.0098],
})

# Objective 3: molecular sensitivity case studies
rank_original = {
    "Ketanserin–ABCB1": [1, 1, 1, 1, 1],
    "Quinapril–ACE": [4, 13, 1, 6, 6],
    "Iloperidone–EPM2A": [63, 208, 3, 14, 6],
}

rank_no_fingerprints = {
    "Ketanserin–ABCB1": [5, 7, 7, 4, 9],
    "Quinapril–ACE": [13, 18, 8, 18, 20],
    "Iloperidone–EPM2A": [32, 45, 54, 46, 20],
}

rank_no_descriptors = {
    "Ketanserin–ABCB1": [1, 1, 1, 1, 1],
    "Quinapril–ACE": [5, 14, 1, 6, 6],
    "Iloperidone–EPM2A": [108, 326, 4, 18, 9],
}

# Objective 4: case-study rank heatmap
heatmap_df = pd.DataFrame({
    "GCN": [1, 4, 63],
    "GraphSAGE": [1, 13, 208],
    "RGCN": [1, 1, 3],
    "RGAT": [1, 6, 14],
    "HGT": [1, 6, 6],
}, index=["Ketanserin–ABCB1", "Quinapril–ACE", "Iloperidone–EPM2A"])

# ------------------------------------------------------------
# SAVE TABLES
# ------------------------------------------------------------
test_summary.to_csv(TAB / "Table_Objective2_Heldout_Test_Summary.csv", index=False)

case_table = pd.DataFrame({
    "Case": ["Ketanserin–ABCB1", "Quinapril–ACE", "Iloperidone–EPM2A"],
    "Drug": ["Ketanserin", "Quinapril", "Iloperidone"],
    "Gene": ["ABCB1", "ACE", "EPM2A"],
})
case_table.to_csv(TAB / "Table_Objective4_Case_Studies.csv", index=False)

rgcn_source_ablation.to_csv(TAB / "Table_Objective3_RGCN_Source_Ablation.csv", index=False)

# ------------------------------------------------------------
# FIGURE 1: node composition
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5))
colors = [ENTITY_COLORS[x] for x in node_counts["Entity"]]
bars = ax.bar(node_counts["Entity"], node_counts["Count"], color=colors, edgecolor="none")
ax.set_title("Heterogeneous knowledge graph composition")
ax.set_xlabel("Entity type")
ax.set_ylabel("Number of nodes")
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
for bar, val in zip(bars, node_counts["Count"]):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        val + max(node_counts["Count"])*0.02,
        f"{val:,}",
        ha="center",
        va="bottom",
        fontsize=11,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.2)
    )
savefig(fig, "Figure_1_KG_Node_Composition.png")

# ------------------------------------------------------------
# FIGURE 2: graph size across seeds
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.5))
bars = ax.bar(edge_counts["Seed"].astype(str), edge_counts["Directed_edges"], color=MODEL_COLORS["RGCN"])
ax.set_title("Graph size across drug-disjoint splits")
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Number of directed edges")
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
for bar, val in zip(bars, edge_counts["Directed_edges"]):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        val + max(edge_counts["Directed_edges"])*0.01,
        f"{val:,}",
        ha="center",
        va="bottom",
        fontsize=11,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.2)
    )
savefig(fig, "Figure_2_Graph_Size_Across_Splits.png")

# ------------------------------------------------------------
# FIGURE 3: validation vs held-out test MRR
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.8))
x = [0, 1]
xticklabels = ["Validation", "Held-out test"]

point_offsets = {
    "MLP": 0.0020,
    "GCN": 0.0040,
    "GraphSAGE": -0.0040,
    "RGCN": 0.0030,
    "RGAT": -0.0030,
    "HGT": 0.0010,
}

for model in MODELS:
    y = [validation_mrr[model], float(test_summary.loc[test_summary.Model.eq(model), "MRR_mean"].iloc[0])]
    ax.plot(x, y, marker="o", linewidth=2.5, markersize=8, color=MODEL_COLORS[model], label=model, zorder=3)
    labels = [f"{y[0]:.3f}", f"{y[1]:.3f}"]
    annotate_line_points(ax, x, y, labels, offset=point_offsets[model], color="black")

ax.set_xticks(x)
ax.set_xticklabels(xticklabels)
ax.set_ylabel("Mean reciprocal rank")
ax.set_title("Validation and held-out test performance")
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
ax.set_ylim(0.336, 0.384)
savefig(fig, "Figure_3_Validation_vs_Test_MRR.png")

# ------------------------------------------------------------
# FIGURES 4-7: held-out test metrics
# ------------------------------------------------------------
def make_metric_bar(metric_mean, metric_sd, ylabel, title, filename, ylim_pad=0.08):
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    values = test_summary[metric_mean].tolist()
    errors = test_summary[metric_sd].tolist()
    colors = [MODEL_COLORS[m] for m in test_summary["Model"]]
    bars = ax.bar(test_summary["Model"], values, yerr=errors, capsize=6, color=colors, edgecolor="none")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ymin = 0
    ymax = max(v + e for v, e in zip(values, errors)) * (1 + ylim_pad)
    ax.set_ylim(ymin, ymax)

    add_bar_labels(ax, bars, values, errors=errors, fmt="{:.3f}", extra_frac=0.01)
    savefig(fig, filename)

make_metric_bar("MRR_mean", "MRR_sd", "MRR", "Held-out test mean reciprocal rank", "Figure_4_Heldout_Test_MRR.png")
make_metric_bar("Hits1_mean", "Hits1_sd", "Hits@1", "Held-out test Hits@1", "Figure_5_Heldout_Test_Hits1.png")
make_metric_bar("Hits10_mean", "Hits10_sd", "Hits@10", "Held-out test Hits@10", "Figure_6_Heldout_Test_Hits10.png")
make_metric_bar("Recall10_mean", "Recall10_sd", "Recall@10", "Held-out test Recall@10", "Figure_7_Heldout_Test_Recall10.png")

# ------------------------------------------------------------
# FIGURE 8: held-out test MRR across five seeds
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.2, 6.0))

seed_label_offsets = {
    "MLP": 0.0035,
    "GCN": -0.0045,
    "GraphSAGE": -0.0070,
    "RGCN": 0.0060,
    "RGAT": 0.0020,
    "HGT": 0.0080,
}

for model in MODELS:
    vals = test_mrr_by_seed[model]
    ax.plot(SEEDS, vals, marker="o", linewidth=2.5, markersize=7.5,
            color=MODEL_COLORS[model], label=model, zorder=3)
    for sx, sy in zip(SEEDS, vals):
        ax.text(
            sx,
            sy + seed_label_offsets[model],
            f"{sy:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.15)
        )

ax.set_title("Held-out test MRR across five splits")
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Test MRR")
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
ax.set_ylim(0.300, 0.405)
savefig(fig, "Figure_8_Heldout_Test_MRR_Across_Seeds.png")

# ------------------------------------------------------------
# FIGURE 9: RGCN source ablation as paired delta MRR
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5.8))

plot_df = rgcn_source_ablation.copy()
plot_df = plot_df[plot_df["Condition"] != "Full graph"]

colors = ["#A8432B", "#397EA3", "#8B6BA8"]
bars = ax.bar(
    plot_df["Condition"],
    plot_df["Delta_MRR"],
    yerr=plot_df["Paired_SD"],
    capsize=6,
    color=colors,
    edgecolor="none"
)

ax.axhline(0, color="black", linewidth=1)
ax.set_ylabel("ΔMRR relative to full graph")
ax.set_title("RGCN biological-source ablation")
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

ylow = min((plot_df["Delta_MRR"] - plot_df["Paired_SD"]).min(), -0.02)
yhigh = max((plot_df["Delta_MRR"] + plot_df["Paired_SD"]).max(), 0.02)
span = yhigh - ylow
ax.set_ylim(ylow - 0.08*span, yhigh + 0.12*span)

for bar, mean, sd in zip(bars, plot_df["Delta_MRR"], plot_df["Paired_SD"]):
    if mean >= 0:
        y = mean + sd + 0.03 * span
        va = "bottom"
    else:
        y = mean - sd - 0.03 * span
        va = "top"
    ax.text(
        bar.get_x() + bar.get_width()/2,
        y,
        f"{mean:+.4f}",
        ha="center",
        va=va,
        fontsize=11,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.2)
    )

savefig(fig, "Figure_9_RGCN_Source_Ablation_Delta_MRR.png")

# ------------------------------------------------------------
# FIGURE 10: cross-model case-study heatmap
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.4, 5.6))

matrix = heatmap_df.values.astype(float)
log_matrix = np.log10(matrix)

im = ax.imshow(log_matrix, aspect="auto", cmap="YlGnBu")

ax.set_xticks(np.arange(len(heatmap_df.columns)))
ax.set_xticklabels(heatmap_df.columns)
ax.set_yticks(np.arange(len(heatmap_df.index)))
ax.set_yticklabels(heatmap_df.index)
ax.set_title("Ranking agreement across selected drug–gene pairs")

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        val = int(matrix[i, j])
        text_color = "white" if log_matrix[i, j] > 1.2 else "#13262F"
        ax.text(j, i, str(val), ha="center", va="center",
                fontsize=12, fontweight="bold", color=text_color)

cbar = fig.colorbar(im, ax=ax)
rank_ticks = [1, 5, 10, 50, 200]
cbar.set_ticks(np.log10(rank_ticks))
cbar.set_ticklabels([str(x) for x in rank_ticks])
cbar.set_label("Rank (lower is better)")

savefig(fig, "Figure_10_Case_Rank_Heatmap.png")

# ------------------------------------------------------------
# FIGURES 11-13: molecular sensitivity per case
# ------------------------------------------------------------
def make_sensitivity_plot(case_name, filename):
    original = np.array(rank_original[case_name], dtype=float)
    no_fp = np.array(rank_no_fingerprints[case_name], dtype=float)
    no_desc = np.array(rank_no_descriptors[case_name], dtype=float)

    delta_fp = no_fp - original
    delta_desc = no_desc - original

    x = np.arange(len(GNN_MODELS))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    bars1 = ax.bar(x - width/2, delta_fp, width, label="Fingerprints removed", color="#B24A2A")
    bars2 = ax.bar(x + width/2, delta_desc, width, label="Descriptors removed", color="#397EA3")

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(GNN_MODELS)
    ax.set_ylabel("Rank change (positive = lower priority)")
    ax.set_title(f"Molecular-feature sensitivity: {case_name}")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    all_vals = np.concatenate([delta_fp, delta_desc])
    ymin = all_vals.min()
    ymax = all_vals.max()
    span = ymax - ymin if ymax != ymin else 1.0
    ax.set_ylim(ymin - 0.15*span - 1, ymax + 0.15*span + 1)

    for bars, vals in [(bars1, delta_fp), (bars2, delta_desc)]:
        for bar, val in zip(bars, vals):
            if abs(val) < 1e-12:
                continue
            if val >= 0:
                y = val + 0.03 * span
                va = "bottom"
            else:
                y = val - 0.03 * span
                va = "top"
            ax.text(
                bar.get_x() + bar.get_width()/2,
                y,
                f"{int(val):+d}",
                ha="center",
                va=va,
                fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.15)
            )

    savefig(fig, filename)

make_sensitivity_plot("Ketanserin–ABCB1", "Figure_11_Molecular_Sensitivity_Ketanserin_ABCB1.png")
make_sensitivity_plot("Quinapril–ACE", "Figure_12_Molecular_Sensitivity_Quinapril_ACE.png")
make_sensitivity_plot("Iloperidone–EPM2A", "Figure_13_Molecular_Sensitivity_Iloperidone_EPM2A.png")

print("=" * 60)
print("REFINED PUBLICATION FIGURES GENERATED")
print("=" * 60)
print("Figures:", FIG)
print("Tables :", TAB)
print("Total figures:", len(list(FIG.glob("*.png"))))
print("Total tables :", len(list(TAB.glob("*.csv"))))
print("SUCCESS")
