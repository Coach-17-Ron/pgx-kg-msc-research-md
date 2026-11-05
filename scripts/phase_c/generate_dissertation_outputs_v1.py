from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ============================================================
# MSc PHARMACOGENOMICS DISSERTATION
# TABLE AND FIGURE GENERATOR
# ============================================================

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "dissertation_outputs_final_v1"
FIG = OUT / "figures"
TAB = OUT / "tables"

if OUT.exists():
    raise FileExistsError(
        f"Output directory already exists: {OUT}\n"
        "Existing outputs will not be overwritten."
    )

FIG.mkdir(parents=True)
TAB.mkdir(parents=True)

SEEDS = [17, 29, 43, 71, 101]
MODELS = ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
GNN_MODELS = ["GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]

COLORS = {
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

METRICS = [
    "MRR",
    "Hits@1",
    "Hits@5",
    "Hits@10",
    "Recall@10",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

def save_table(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    with open(TAB / f"{name}.tex", "w") as handle:
        handle.write(
            df.to_latex(index=False, escape=True)
        )
    print(f"TABLE  {name}", flush=True)

def save_figure(fig, name):
    fig.savefig(
        FIG / f"{name}.png",
        dpi=400,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        FIG / f"{name}.svg",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"FIGURE {name}", flush=True)

def clean_axis(ax, grid_axis="y"):
    ax.grid(
        axis=grid_axis,
        linestyle="--",
        linewidth=0.6,
        alpha=0.25,
    )
    ax.set_axisbelow(True)

def label_bars(ax, bars, fmt="{:.3f}"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

def checkpoint_path(model, seed, condition="full"):
    if model == "MLP":
        return (
            ROOT / "molecular_matched_v1"
            / f"seed_{seed}" / "best_checkpoint.pt"
        )
    if model in ("GCN", "GraphSAGE"):
        architecture = (
            "gcn" if model == "GCN" else "sage"
        )
        setting = (
            "string" if condition == "full"
            else "no_neighbour"
        )
        return (
            ROOT / "string_gnn_v1"
            / f"seed_{seed}" / architecture
            / setting / "full30" / "best_checkpoint.pt"
        )
    folder = {
        "RGCN": "rgcn_v1",
        "RGAT": "rgat_blocks8_v1",
        "HGT": "hgt_v1",
    }[model]
    setting = (
        "heterogeneous" if condition == "full"
        else "no_edges"
    )
    return (
        ROOT / folder / f"seed_{seed}"
        / setting / "full30" / "best_checkpoint.pt"
    )

def validation_record(model, seed, condition="full"):
    ckpt = torch.load(
        checkpoint_path(model, seed, condition),
        map_location="cpu",
        weights_only=False,
    )
    v = ckpt["validation_metrics"]
    record = {
        "Model": model,
        "Seed": seed,
        "Condition": condition,
    }
    for metric in METRICS:
        record[metric] = float(v[metric])
    return record

print("\n========================================")
print("GENERATING MSc DISSERTATION OUTPUTS")
print("========================================\n")

# ============================================================
# OBJECTIVE 1: KNOWLEDGE GRAPH CONSTRUCTION
# ============================================================

print("\nOBJECTIVE 1: KNOWLEDGE GRAPH\n")

nodes = pd.DataFrame([
    ("Chemical", 1341),
    ("Disease", 564),
    ("Gene", 4555),
    ("Haplotype", 595),
    ("Pathway", 2092),
    ("Variant", 3280),
], columns=["Node type", "Count"])

assert nodes["Count"].sum() == 12427
nodes["Percentage"] = (
    100 * nodes["Count"] / nodes["Count"].sum()
).round(2)

save_table(nodes, "O1_Table1_Node_Composition")

fig, ax = plt.subplots(figsize=(8.5, 5.1))
bars = ax.bar(
    nodes["Node type"],
    nodes["Count"],
    color=[
        ENTITY_COLORS[n]
        for n in nodes["Node type"]
    ],
    width=0.65,
)
ax.set_ylabel("Number of nodes")
ax.set_xlabel("Entity type")
ax.set_title("Heterogeneous knowledge graph composition")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_ylim(0, nodes["Count"].max() * 1.16)
clean_axis(ax)
label_bars(ax, bars, "{:,.0f}")
fig.tight_layout()
save_figure(fig, "O1_Figure1_Node_Composition")

# Graph view edge counts are directed message-passing edges.
graph_edges = pd.DataFrame({
    "Seed": SEEDS,
    "Directed edges": [
        183758, 181762, 188462, 184988, 182942
    ],
    "Relation types": [22] * 5,
    "Candidate genes": [1717] * 5,
})

# Verify against graph files rather than trusting constants.
graph_root = ROOT / "heterogeneous_view_v1"

for i, seed in enumerate(SEEDS):
    graph = torch.load(
        graph_root / f"seed_{seed}.pt",
        map_location="cpu",
        weights_only=False,
    )
    measured = sum(
        int(graph[rel].edge_index.shape[1])
        for rel in graph.edge_types
    )
    assert measured == graph_edges.loc[i, "Directed edges"], (
        f"Seed {seed}: expected "
        f"{graph_edges.loc[i, 'Directed edges']}, "
        f"found {measured}"
    )
    assert len(graph.edge_types) == 22

save_table(graph_edges, "O1_Table2_Graph_Statistics_By_Seed")

fig, ax = plt.subplots(figsize=(8.5, 5.1))
bars = ax.bar(
    graph_edges["Seed"].astype(str),
    graph_edges["Directed edges"],
    color="#1F7A70",
    width=0.62,
)
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Number of directed edges")
ax.set_title("Graph size across drug-disjoint splits")
ax.set_ylim(0, 210000)
clean_axis(ax)
label_bars(ax, bars, "{:,.0f}")
fig.tight_layout()
save_figure(fig, "O1_Figure2_Edge_Counts_By_Seed")

# Source and relation inventory from graph metadata.
manifest = json.loads(
    (graph_root / "manifest.json").read_text()
)
relations = manifest["relation_vocabulary"]

relation_table = pd.DataFrame(
    relations,
    columns=["Source node", "Relation", "Target node"]
)
save_table(
    relation_table,
    "O1_Table3_Heterogeneous_Relation_Vocabulary"
)

# ============================================================
# OBJECTIVE 2: DRUG-GENE PREDICTION
# ============================================================

print("\nOBJECTIVE 2: MODEL PERFORMANCE\n")

validation = pd.DataFrame([
    validation_record(model, seed)
    for model in MODELS
    for seed in SEEDS
])

save_table(
    validation,
    "O2_Table1_Validation_Per_Seed"
)

validation_summary = (
    validation.groupby("Model", sort=False)[METRICS]
    .agg(["mean", "std"])
)

validation_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in validation_summary.columns
]

validation_summary = (
    validation_summary.reset_index()
)

save_table(
    validation_summary,
    "O2_Table2_Validation_Summary"
)

test_path = (
    ROOT / "final_test_evaluation_v1"
    / "per_seed_metrics.csv"
)

test = pd.read_csv(test_path)
test = test.rename(
    columns={"model": "Model", "seed": "Seed"}
)

assert len(test) == 30
assert set(test["Model"]) == set(MODELS)
assert set(test["Seed"]) == set(SEEDS)
assert not test.duplicated(
    ["Model", "Seed"]
).any()

save_table(test, "O2_Table3_Test_Per_Seed")

test_summary = (
    test.groupby("Model", sort=False)[METRICS]
    .agg(["mean", "std"])
)

test_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in test_summary.columns
]

test_summary = test_summary.reset_index()

save_table(
    test_summary,
    "O2_Table4_Final_Test_Summary"
)

# Main performance figure with mean and SD.
def performance_figure(summary, metric, title, name):
    summary = (
        summary.set_index("Model")
        .loc[MODELS]
        .reset_index()
    )

    means = summary[f"{metric}_mean"].to_numpy()
    stds = summary[f"{metric}_std"].to_numpy()

    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    bars = ax.bar(
        MODELS,
        means,
        yerr=stds,
        capsize=4,
        error_kw={
            "ecolor": "#343434",
            "elinewidth": 1.1,
        },
        color=[COLORS[m] for m in MODELS],
        width=0.65,
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Model")
    ax.set_title(title)
    ax.set_ylim(
        0,
        max(means + stds) * 1.23
    )
    clean_axis(ax)
    label_bars(ax, bars)
    fig.tight_layout()
    save_figure(fig, name)

performance_figure(
    validation_summary,
    "MRR",
    "Validation mean reciprocal rank",
    "O2_Figure1_Validation_MRR",
)

performance_figure(
    test_summary,
    "MRR",
    "Held-out test mean reciprocal rank",
    "O2_Figure2_Test_MRR",
)

performance_figure(
    test_summary,
    "Hits@1",
    "Held-out test Hits@1",
    "O2_Figure3_Test_Hits1",
)

performance_figure(
    test_summary,
    "Hits@10",
    "Held-out test Hits@10",
    "O2_Figure4_Test_Hits10",
)

performance_figure(
    test_summary,
    "Recall@10",
    "Held-out test Recall@10",
    "O2_Figure5_Test_Recall10",
)

# Paired validation versus test MRR.
val_mrr = validation_summary.set_index("Model")["MRR_mean"]
tst_mrr = test_summary.set_index("Model")["MRR_mean"]

compare = pd.DataFrame({
    "Model": MODELS,
    "Validation MRR": [
        val_mrr[m] for m in MODELS
    ],
    "Test MRR": [
        tst_mrr[m] for m in MODELS
    ],
})

compare["Test minus validation"] = (
    compare["Test MRR"] - compare["Validation MRR"]
)

save_table(
    compare,
    "O2_Table5_Validation_Test_Comparison"
)

fig, ax = plt.subplots(figsize=(9, 5.5))
positions = np.arange(len(MODELS))

for i, model in enumerate(MODELS):
    ax.plot(
        [0, 1],
        [
            val_mrr[model],
            tst_mrr[model],
        ],
        color=COLORS[model],
        marker="o",
        linewidth=2,
        markersize=7,
        label=model,
    )

ax.set_xticks([0, 1], ["Validation", "Held-out test"])
ax.set_ylabel("Mean reciprocal rank")
ax.set_title("Validation and held-out test performance")
ax.set_xlim(-0.15, 1.15)
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    frameon=False,
)
clean_axis(ax)
fig.tight_layout()
save_figure(fig, "O2_Figure6_Validation_Test_MRR")

# Seed-level test variability.
fig, ax = plt.subplots(figsize=(9.2, 5.5))

for model in MODELS:
    part = (
        test[test["Model"] == model]
        .set_index("Seed")
        .loc[SEEDS]
    )

    ax.plot(
        [str(s) for s in SEEDS],
        part["MRR"],
        label=model,
        color=COLORS[model],
        linewidth=1.9,
        marker="o",
        markersize=5,
    )

ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Test MRR")
ax.set_title("Held-out test MRR across five splits")
ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    frameon=False,
)
clean_axis(ax)
fig.tight_layout()
save_figure(fig, "O2_Figure7_Test_MRR_By_Seed")

# ============================================================
# OBJECTIVE 3: INTERPRETABILITY
# ============================================================

print("\nOBJECTIVE 3: INTERPRETABILITY\n")

# Matched trained graph/no-graph checkpoint comparison.
graph_records = []

for model in GNN_MODELS:
    for seed in SEEDS:
        full = validation_record(
            model, seed, "full"
        )
        ablated = validation_record(
            model, seed, "no_edges"
        )

        record = {
            "Model": model,
            "Seed": seed,
        }
        for metric in METRICS:
            record[f"Full_{metric}"] = full[metric]
            record[f"Ablated_{metric}"] = ablated[metric]
            record[f"Delta_{metric}"] = (
                full[metric] - ablated[metric]
            )

        graph_records.append(record)

graph_effect = pd.DataFrame(graph_records)

save_table(
    graph_effect,
    "O3_Table1_Graph_Effect_Per_Seed"
)

graph_summary = (
    graph_effect.groupby("Model", sort=False)[
        [f"Delta_{m}" for m in METRICS]
    ]
    .agg(["mean", "std"])
)

graph_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in graph_summary.columns
]

graph_summary = graph_summary.reset_index()

save_table(
    graph_summary,
    "O3_Table2_Graph_Effect_Summary"
)

ordered = graph_summary.set_index("Model").loc[GNN_MODELS]

fig, ax = plt.subplots(figsize=(8.8, 5.3))
means = ordered["Delta_MRR_mean"].to_numpy()
stds = ordered["Delta_MRR_std"].to_numpy()

ax.axhline(0, color="#444444", linewidth=1)

bars = ax.bar(
    GNN_MODELS,
    means,
    yerr=stds,
    capsize=4,
    color=[COLORS[m] for m in GNN_MODELS],
    width=0.62,
)

ax.set_ylabel("ΔMRR (full graph minus no-graph)")
ax.set_xlabel("Architecture")
ax.set_title("Contribution of graph context to validation MRR")
clean_axis(ax)
fig.tight_layout()
save_figure(fig, "O3_Figure1_Graph_Effect_MRR")

# RGCN source ablations: matched trained checkpoints.
source_variants = {
    "Full graph": None,
    "Without ClinPGx": "without_ClinPGx",
    "Without STRING": "without_STRING",
    "Without Reactome": "without_Reactome",
}

source_rows = []

for condition, folder in source_variants.items():
    for seed in SEEDS:
        if folder is None:
            path = checkpoint_path("RGCN", seed)
        else:
            path = (
                ROOT / "rgcn_source_ablation_v1"
                / folder
                / f"seed_{seed}"
                / "heterogeneous/full30/best_checkpoint.pt"
            )

        if not path.is_file():
            raise FileNotFoundError(path)

        ckpt = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        row = {
            "Condition": condition,
            "Seed": seed,
        }
        for metric in METRICS:
            row[metric] = float(
                ckpt["validation_metrics"][metric]
            )

        source_rows.append(row)

sources = pd.DataFrame(source_rows)

save_table(
    sources,
    "O3_Table3_RGCN_Source_Ablation_Per_Seed"
)

source_summary = (
    sources.groupby("Condition", sort=False)[METRICS]
    .agg(["mean", "std"])
)

source_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in source_summary.columns
]

source_summary = source_summary.reset_index()

save_table(
    source_summary,
    "O3_Table4_RGCN_Source_Ablation_Summary"
)

palette = {
    "Full graph": "#1F7A70",
    "Without ClinPGx": "#A8432B",
    "Without STRING": "#397EA3",
    "Without Reactome": "#8B6BA8",
}

fig, ax = plt.subplots(figsize=(9, 5.4))
bars = ax.bar(
    source_summary["Condition"],
    source_summary["MRR_mean"],
    yerr=source_summary["MRR_std"],
    capsize=4,
    color=[
        palette[c]
        for c in source_summary["Condition"]
    ],
    width=0.65,
)
ax.set_ylabel("Validation MRR")
ax.set_title("RGCN biological-source ablation")
ax.set_ylim(
    0,
    max(
        source_summary["MRR_mean"]
        + source_summary["MRR_std"]
    ) * 1.22
)
clean_axis(ax)
label_bars(ax, bars)
fig.tight_layout()
save_figure(fig, "O3_Figure2_RGCN_Source_Ablation")

# Prediction-level molecular feature sensitivity.
molecular_path = (
    ROOT / "cross_model_case_explanations_v1.csv"
)

molecular = pd.read_csv(molecular_path)

save_table(
    molecular,
    "O3_Table5_Prediction_Molecular_Perturbations"
)

# Prediction-level graph sensitivity.
graph_case_path = (
    ROOT / "cross_model_graph_explanations_v1.csv"
)

graph_cases = pd.read_csv(graph_case_path)

save_table(
    graph_cases,
    "O3_Table6_Prediction_Graph_Perturbations"
)

# Plot original versus perturbed ranks for molecular
# features: one figure per selected case.
case_labels = {
    "top1_agreement": "Ketanserin–ABCB1",
    "top1_disagreement": "Quinapril–ACE",
    "rank_disagreement": "Iloperidone–EPM2A",
}

for case, title in case_labels.items():
    sub = molecular[
        molecular["case"] == case
    ].copy()

    rows = []
    for model in GNN_MODELS:
        for intervention in (
            "no_fingerprints",
            "no_descriptors",
        ):
            r = sub[
                (sub["model"] == model)
                & (sub["intervention"] == intervention)
            ].iloc[0]

            rows.append({
                "Model": model,
                "Intervention": intervention,
                "Rank change": int(r["rank_change"]),
            })

    chart = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    positions = np.arange(len(GNN_MODELS))
    width = 0.36

    for j, intervention in enumerate(
        ("no_fingerprints", "no_descriptors")
    ):
        vals = [
            chart[
                (chart["Model"] == model)
                & (
                    chart["Intervention"]
                    == intervention
                )
            ]["Rank change"].iloc[0]
            for model in GNN_MODELS
        ]

        ax.bar(
            positions + (j - 0.5) * width,
            vals,
            width,
            color=(
                "#A8432B" if j == 0
                else "#397EA3"
            ),
            label=(
                "Fingerprints removed" if j == 0
                else "Descriptors removed"
            ),
        )

    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_xticks(positions, GNN_MODELS)
    ax.set_ylabel(
        "Rank change (positive = lower priority)"
    )
    ax.set_title(f"Molecular-feature sensitivity: {title}")
    ax.legend(frameon=False)
    clean_axis(ax)
    fig.tight_layout()

    save_figure(
        fig,
        f"O3_Figure_Molecular_{case}",
    )

# ============================================================
# OBJECTIVE 4: BIOLOGICAL CONTEXTUALISATION
# ============================================================

print("\nOBJECTIVE 4: BIOLOGICAL VALIDATION\n")

cases = pd.read_csv(
    ROOT / "cross_model_cases_seed17_v1.csv"
)

save_table(
    cases,
    "O4_Table1_Selected_Drug_Gene_Rankings"
)

overlap = pd.read_csv(
    ROOT / "objective4_publication_overlap_v1.csv"
)

save_table(
    overlap,
    "O4_Table2_Publication_Overlap"
)

evidence_path = ROOT / "phenotype_evidence_v1.json"

with open(evidence_path) as f:
    evidence = json.load(f)

evidence_rows = []

for case, content in evidence["cases"].items():
    row = {
        "Case": case,
        "Gene": content["gene_name"],
        "Incident edges": content["incident_edges"],
    }

    for source_type, count in content["counts"].items():
        row[source_type] = count

    evidence_rows.append(row)

evidence_table = (
    pd.DataFrame(evidence_rows)
    .fillna(0)
)

save_table(
    evidence_table,
    "O4_Table3_Gene_Centred_Graph_Evidence"
)

# Selected prediction rank heatmap.
ranks = cases.pivot(
    index="selection",
    columns="model",
    values="rank"
)

ranks = ranks.reindex(
    index=[
        "top1_agreement",
        "top1_disagreement",
        "rank_disagreement",
    ],
    columns=GNN_MODELS,
)

assert not ranks.isna().any().any()

fig, ax = plt.subplots(figsize=(9.4, 4.4))

# Log transform only for display; annotations show
# the actual rank to avoid misleading interpretation.
display_values = np.log10(ranks.to_numpy())

im = ax.imshow(
    display_values,
    cmap="YlGnBu",
    aspect="auto",
)

ax.set_xticks(
    np.arange(len(GNN_MODELS)),
    GNN_MODELS,
)

ax.set_yticks(
    np.arange(len(ranks)),
    [
        "Ketanserin–ABCB1",
        "Quinapril–ACE",
        "Iloperidone–EPM2A",
    ],
)

for i in range(len(ranks)):
    for j in range(len(GNN_MODELS)):
        value = int(ranks.iloc[i, j])
        ax.text(
            j, i, str(value),
            ha="center", va="center",
            color=(
                "white"
                if display_values[i, j] > 1.6
                else "#13262F"
            ),
            fontsize=10,
            fontweight="bold",
        )

cb = fig.colorbar(im, ax=ax)
cb.set_label("log10(rank), lower is better")

ax.set_title(
    "Ranking agreement across selected drug–gene pairs"
)

fig.tight_layout()
save_figure(fig, "O4_Figure1_Case_Study_Rank_Heatmap")

print("\n========================================")
print("SUCCESS: ALL OUTPUTS GENERATED")
print("========================================")
print("Output directory:", OUT.resolve())
print("Figures:", len(list(FIG.glob("*.png"))))
print("Tables:", len(list(TAB.glob("*.csv"))))
print("Each figure also has PDF and SVG versions.")
print("========================================")
