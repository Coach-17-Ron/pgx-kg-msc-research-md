from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "objective1_4_evidence_v1"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]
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
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=400 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=.22,
        )
    plt.close(fig)
    print("FIGURE:", name, flush=True)

def write(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    print("TABLE:", name, flush=True)

def panel(ax, letter):
    ax.text(
        -0.10, 1.07, letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=13,
        ha="right",
        va="bottom",
    )

# ============================================================
# OBJECTIVE 1: READ THE FIVE ACTUAL GRAPH VIEWS
# ============================================================

print("\n=== OBJECTIVE 1 ===")

relation_rows = []
node_rows = []

for seed in SEEDS:
    path = ROOT / "heterogeneous_view_v1" / f"seed_{seed}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)

    graph = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not hasattr(graph, "edge_types") or not hasattr(graph, "node_types"):
        raise TypeError(
            f"Unexpected graph object for seed {seed}: {type(graph)}"
        )

    for entity in graph.node_types:
        count = graph[entity].num_nodes
        if count is None:
            raise ValueError(
                f"Node count unavailable: seed {seed}, {entity}"
            )

        node_rows.append({
            "Seed": seed,
            "Entity": str(entity),
            "Nodes": int(count),
        })

    for src, rel, dst in graph.edge_types:
        edges = graph[(src, rel, dst)].edge_index
        relation_rows.append({
            "Seed": seed,
            "Source entity": str(src),
            "Relation": str(rel),
            "Target entity": str(dst),
            "Directed edges": int(edges.shape[1]),
        })

    print(
        f"Seed {seed}: "
        f"{len(graph.node_types)} node types, "
        f"{len(graph.edge_types)} relation types"
    )

nodes = pd.DataFrame(node_rows)
relations = pd.DataFrame(relation_rows)

write(nodes, "O1_Node_Counts_By_Seed")
write(relations, "O1_Complete_Relation_Inventory")

# Preserve typed relation identities.
relations["Typed relation"] = (
    relations["Source entity"]
    + " | "
    + relations["Relation"]
    + " | "
    + relations["Target entity"]
)

relation_matrix = relations.pivot_table(
    index="Typed relation",
    columns="Seed",
    values="Directed edges",
    aggfunc="sum",
    fill_value=0,
).reindex(columns=SEEDS)

write(
    relation_matrix.reset_index(),
    "O1_Relation_Counts_Across_Five_Views"
)

node_matrix = nodes.pivot_table(
    index="Entity",
    columns="Seed",
    values="Nodes",
    aggfunc="sum",
    fill_value=0,
).reindex(columns=SEEDS)

graph_summary = pd.DataFrame({
    "Seed": SEEDS,
    "Nodes": [
        int(node_matrix[s].sum())
        for s in SEEDS
    ],
    "Directed edges": [
        int(relation_matrix[s].sum())
        for s in SEEDS
    ],
    "Nonempty typed relations": [
        int((relation_matrix[s] > 0).sum())
        for s in SEEDS
    ],
})
write(graph_summary, "O1_Graph_Statistics_Verified")

# A-B: graph composition and edge counts
fig, axes = plt.subplots(
    1, 2, figsize=(13.5, 5.1),
    gridspec_kw={"width_ratios": [1.2, 1]},
)

ax = axes[0]
panel(ax, "A")

counts = (
    nodes[nodes.Seed == SEEDS[0]]
    .sort_values("Nodes")
)
bars = ax.barh(
    counts["Entity"],
    counts["Nodes"],
    color=[
        ENTITY_COLORS.get(e, "#7A858B")
        for e in counts["Entity"]
    ],
)
ax.set_xlim(0, counts["Nodes"].max() * 1.22)
ax.set_title("Node composition")
ax.set_xlabel("Number of nodes")
ax.grid(axis="x", alpha=.2)
ax.set_axisbelow(True)

for bar in bars:
    ax.text(
        bar.get_width() + 60,
        bar.get_y() + bar.get_height()/2,
        f"{bar.get_width():,.0f}",
        va="center",
    )

ax = axes[1]
panel(ax, "B")
x = np.arange(len(SEEDS))
values = graph_summary["Directed edges"].to_numpy()
bars = ax.bar(
    x, values,
    color="#1F7A70",
    width=.65,
)
ax.set_xticks(x, [str(s) for s in SEEDS])
ax.set_ylim(0, values.max() * 1.18)
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Directed message-passing edges")
ax.set_title("Graph size across five views")
ax.grid(axis="y", alpha=.2)
ax.set_axisbelow(True)

for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + values.max()*.017,
        f"{bar.get_height():,.0f}",
        ha="center",
        fontsize=8.5,
    )

save(fig, "O1_Graph_Composition_Panels")

# C: complete relation inventory across five views
fig, ax = plt.subplots(figsize=(11, max(6.5, len(relation_matrix)*.36)))

data = relation_matrix.to_numpy(dtype=float)
masked = np.ma.masked_where(data <= 0, data)

positive = data[data > 0]
if len(positive) == 0:
    raise ValueError("No nonzero graph edges detected")

im = ax.imshow(
    masked,
    aspect="auto",
    cmap="YlGnBu",
    norm=LogNorm(
        vmin=max(1, positive.min()),
        vmax=max(positive.max(), positive.min()*1.001),
    ),
)

ax.set_yticks(
    range(len(relation_matrix)),
    relation_matrix.index,
    fontsize=8,
)
ax.set_xticks(
    range(len(SEEDS)),
    [str(s) for s in SEEDS],
)
ax.set_xlabel("Drug-disjoint split seed")
ax.set_title("Directed edge counts by typed relation")

cbar = fig.colorbar(im, ax=ax, pad=.02)
cbar.set_label("Directed edges (logarithmic scale)")

save(fig, "O1_Relation_Composition_Five_Views")

# No guessed source assignments from relation names.
# The typed relation table can be mapped to source datasets
# once original construction metadata is verified.

# ============================================================
# OBJECTIVE 4: USE ORIGINAL EVIDENCE RECORDS
# ============================================================

print("\n=== OBJECTIVE 4 ===")

evidence_file = ROOT / "phenotype_evidence_v1.json"
overlap_file = ROOT / "objective4_publication_overlap_v1.csv"
gene_file = (
    ROOT / "dissertation_outputs_final_v1"
    / "tables/O4_Table3_Gene_Centred_Graph_Evidence.csv"
)

evidence = json.loads(evidence_file.read_text())
overlap = pd.read_csv(overlap_file)
gene = pd.read_csv(gene_file)

assert "cases" in evidence
assert len(evidence["cases"]) == 3
assert len(gene) == 3

# Record the original evidence without replacing its wording.
case_records = []
for key, record in evidence["cases"].items():
    case_records.append({
        "Case identifier": key,
        "Evidence JSON": json.dumps(
            record, ensure_ascii=False, default=str
        ),
    })

write(
    pd.DataFrame(case_records),
    "O4_Original_Phenotype_Evidence_Records"
)
write(overlap, "O4_Original_Publication_Overlap")
write(gene, "O4_Original_Gene_Centred_Evidence")

# Aggregate source-labelled columns already present
# in the original evidence table.
source_columns = {
    "ClinPGx": [
        c for c in gene.columns
        if c.startswith("ClinPGx|")
    ],
    "Reactome": [
        c for c in gene.columns
        if c.startswith("Reactome|")
    ],
    "STRING": [
        c for c in gene.columns
        if c.startswith("STRING|")
    ],
}

assert all(source_columns.values()), (
    "Expected evidence columns not found: "
    + repr(source_columns)
)

case_names = gene["Case"].astype(str).tolist()
source_totals = pd.DataFrame({
    "Case": case_names,
})

for source, columns in source_columns.items():
    numeric = gene[columns].apply(pd.to_numeric, errors="raise")
    source_totals[source] = numeric.sum(axis=1)

source_totals["Total grouped edges"] = (
    source_totals[["ClinPGx", "Reactome", "STRING"]]
    .sum(axis=1)
)

write(source_totals, "O4_Evidence_Counts_By_Source")

fig, ax = plt.subplots(figsize=(10.8, 5.1))
panel(ax, "A")

y = np.arange(len(source_totals))
left = np.zeros(len(y))
source_colors = {
    "ClinPGx": "#1F7A70",
    "Reactome": "#8B6BA8",
    "STRING": "#397EA3",
}

for source in ("ClinPGx", "Reactome", "STRING"):
    values = source_totals[source].to_numpy(dtype=float)
    ax.barh(
        y, values, left=left,
        color=source_colors[source],
        height=.55,
        label=source,
    )
    left += values

ax.set_yticks(y, case_names)
ax.invert_yaxis()
ax.set_xlim(0, max(left)*1.20)
ax.set_xlabel("Incident gene-centred graph edges")
ax.set_title(
    "Biological context of selected pharmacogenomic genes"
)
ax.grid(axis="x", alpha=.2)
ax.set_axisbelow(True)
ax.legend(
    ncol=3,
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(.5, -0.28),
)

for yi, total in enumerate(left):
    ax.text(total + 1, yi, f"{int(total)}", va="center")

save(fig, "O4_Gene_Centred_Evidence_Context")

# Keep publication overlap in its original format until
# its exact column names and definitions are verified.
print("\nPUBLICATION OVERLAP COLUMNS:")
print(list(overlap.columns))
print("\nPUBLICATION OVERLAP RECORDS:")
print(overlap.to_string(index=False))

print("\nPHENOTYPE EVIDENCE CASES:")
for key in evidence["cases"]:
    print(" -", key)

print("\nSUCCESS")
print("Figures:", FIG)
print("Tables:", TAB)
print(
    "IMPORTANT: Gene-centred evidence counts are NOT "
    "independent biological validation."
)
