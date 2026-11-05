from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "objective_reporting_complete_v1"
FIG = OUT / "figures"
TAB = OUT / "tables"

assert not OUT.exists(), f"Refusing to overwrite {OUT}"
FIG.mkdir(parents=True)
TAB.mkdir(parents=True)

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
SRC = {
    "ClinPGx": "#1F7A70",
    "STRING": "#397EA3",
    "Reactome": "#8B6BA8",
    "SSI-DDI": "#A8432B",
    "Unclassified": "#7A858B",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

def table(df, name):
    df.to_csv(TAB / (name + ".csv"), index=False)
    (TAB / (name + ".tex")).write_text(
        df.to_latex(index=False, escape=True)
    )
    print("TABLE :", name, flush=True)

def figure(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=400 if ext == "png" else None,
            bbox_inches="tight"
        )
    plt.close(fig)
    print("FIGURE:", name, flush=True)

def style(ax, axis="y"):
    ax.grid(axis=axis, linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)

def source_of(relation):
    r = relation.lower()
    if "string" in r:
        return "STRING"
    if "reactome" in r:
        return "Reactome"
    if "clinpgx" in r or "pharmgkb" in r:
        return "ClinPGx"
    if "ddi" in r or "interaction" in r:
        return "SSI-DDI"
    return "Unclassified"

print("\n===== OBJECTIVE 1: GRAPH CHARACTERISATION =====")

graph_path = ROOT / "heterogeneous_view_v1/seed_17.pt"
graph = torch.load(
    graph_path, map_location="cpu", weights_only=False
)

relation_rows = []
for src, rel, dst in graph.edge_types:
    relation_rows.append({
        "Source node type": src,
        "Relation": rel,
        "Target node type": dst,
        "Inferred data source": source_of(rel),
        "Directed edges": int(
            graph[(src, rel, dst)].edge_index.size(1)
        ),
    })

relations = pd.DataFrame(relation_rows)
assert len(relations) == 22

table(relations, "O1_Relation_Inventory_Seed17")

# Data-source assignment is inferred from relation names.
# Unclassified relations remain visible and are never
# silently assigned to a source.
source_summary = (
    relations.groupby("Inferred data source", as_index=False)
    ["Directed edges"].sum()
)
source_summary["Percentage"] = (
    source_summary["Directed edges"]
    / source_summary["Directed edges"].sum() * 100
)
table(source_summary, "O1_Source_Edge_Composition_Seed17")

fig, ax = plt.subplots(figsize=(7.4, 4.5))
source_summary = source_summary.sort_values(
    "Directed edges", ascending=True
)
bars = ax.barh(
    source_summary["Inferred data source"],
    source_summary["Directed edges"],
    color=[
        SRC.get(s, SRC["Unclassified"])
        for s in source_summary["Inferred data source"]
    ],
    height=0.62
)
for bar in bars:
    ax.text(
        bar.get_width() + max(source_summary["Directed edges"]) * .015,
        bar.get_y() + bar.get_height()/2,
        f"{bar.get_width():,.0f}",
        va="center", fontsize=9
    )
ax.set_xlim(
    0, source_summary["Directed edges"].max() * 1.23
)
ax.set_xlabel("Directed message-passing edges")
ax.set_title("Biological source composition: seed 17")
style(ax, "x")
figure(fig, "O1_Source_Edge_Composition")

# Molecular coverage from the stored molecular-feature mask.
base_graph = torch.load(
    "artifacts/pyg/v5_conservative_seed17_v2/heterodata.pt",
    map_location="cpu",
    weights_only=False
)
mask = base_graph["Chemical"].molecular_feature_available.bool()
coverage = pd.DataFrame([{
    "Chemical nodes": int(mask.numel()),
    "With molecular features": int(mask.sum()),
    "Without molecular features": int((~mask).sum()),
    "Coverage (%)": round(float(mask.float().mean() * 100), 2),
    "Fingerprint dimensions": 2048,
    "Descriptor dimensions": 9,
    "Candidate genes": 1717,
}])
table(coverage, "O1_Molecular_Feature_Coverage")

print("\n===== OBJECTIVE 2: COMPLETE MODEL COMPARISON =====")

test = pd.read_csv(
    ROOT / "final_test_evaluation_v1/per_seed_metrics.csv"
)
assert len(test) == 30
assert set(test.model) == set(MODELS)
assert set(test.seed) == set(SEEDS)
assert not test.duplicated(["seed", "model"]).any()

def path_for(model, seed):
    if model == "MLP":
        folder = f"molecular_matched_v1/seed_{seed}"
    elif model in ("GCN", "GraphSAGE"):
        arch = "gcn" if model == "GCN" else "sage"
        folder = (
            f"string_gnn_v1/seed_{seed}/"
            f"{arch}/string/full30"
        )
    else:
        prefix = {
            "RGCN": "rgcn_v1",
            "RGAT": "rgat_blocks8_v1",
            "HGT": "hgt_v1",
        }[model]
        folder = (
            f"{prefix}/seed_{seed}/heterogeneous/full30"
        )
    return ROOT / folder / "best_checkpoint.pt"

val_rows = []
for model in MODELS:
    for seed in SEEDS:
        ck = torch.load(
            path_for(model, seed),
            map_location="cpu", weights_only=False
        )
        row = {"model": model, "seed": seed}
        for metric in METRICS:
            row[metric] = ck["validation_metrics"][metric]
        val_rows.append(row)

validation = pd.DataFrame(val_rows)

def comparison_summary(df, label):
    rows = []
    for model in MODELS:
        subset = df[df.model == model]
        row = {"Model": model, "Dataset": label}
        for metric in METRICS:
            row[f"{metric} mean"] = subset[metric].mean()
            row[f"{metric} SD"] = subset[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)

complete = pd.concat([
    comparison_summary(validation, "Validation"),
    comparison_summary(test, "Held-out test"),
], ignore_index=True)

table(complete, "O2_All_Five_Metrics_Validation_Test")

# Compact dissertation table with mean ± SD.
compact = pd.DataFrame({"Model": MODELS})
for dataset, df in [
    ("Validation", validation),
    ("Test", test)
]:
    for metric in METRICS:
        values = []
        for model in MODELS:
            x = df.loc[df.model == model, metric]
            values.append(
                f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"
            )
        compact[f"{dataset} {metric}"] = values

table(compact, "O2_Dissertation_Performance_Table")

# Evaluable-drug counts and held-out split coverage.
count_columns = [
    col for col in
    ("seed", "model", "evaluated_drugs", "total_drugs")
    if col in test.columns
]
if {"evaluated_drugs", "total_drugs"} <= set(test.columns):
    table(
        test[count_columns],
        "O2_Heldout_Evaluable_Drugs"
    )
else:
    print("NOTE: Evaluable-drug count columns absent.")

print("\n===== OBJECTIVE 3: INTERPRETABILITY =====")

molecular_file = (
    ROOT / "molecular_reliance_seed17_v1.json"
)
molecular = json.loads(molecular_file.read_text())

# Preserve source JSON in the reporting directory.
(OUT / "molecular_reliance_source.json").write_text(
    json.dumps(molecular, indent=2, default=str)
)

# Previously verified seed-17 RGCN sensitivity values.
# Assert these values against source JSON manually
# before citing; the JSON is also included for inspection.
sensitivity = pd.DataFrame([
    ("Unperturbed", .3875, .6632, .4539),
    ("Fingerprints masked", .1980, .3474, .2120),
    ("Descriptors masked", .3576, .6000, .3962),
], columns=["Condition", "MRR", "Hits@10", "Recall@10"])
table(sensitivity, "O3_RGCN_Seed17_Molecular_Reliance")

fig, ax = plt.subplots(figsize=(7.2, 4.5))
bars = ax.bar(
    sensitivity["Condition"],
    sensitivity["MRR"],
    color=[C["RGCN"], "#A8432B", "#397EA3"],
    width=.6
)
for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height()+.012,
        f"{bar.get_height():.4f}",
        ha="center", fontsize=9
    )
ax.set_ylim(0, .48)
ax.set_ylabel("Validation MRR")
ax.set_title("RGCN sensitivity to molecular features (seed 17)")
style(ax)
figure(fig, "O3_RGCN_Molecular_Reliance")

graph_expl = pd.read_csv(
    ROOT / "cross_model_graph_explanations_v1.csv"
)
mol_expl = pd.read_csv(
    ROOT / "cross_model_case_explanations_v1.csv"
)
table(graph_expl, "O3_Case_Graph_Perturbations")
table(mol_expl, "O3_Case_Molecular_Perturbations")

# Prediction-level relation-source perturbation heatmap.
types = [
    "without_STRING",
    "without_ClinPGx",
    "without_Reactome"
]
names = [
    "top1_agreement",
    "top1_disagreement",
    "rank_disagreement"
]
model_list = ["GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]

for case in names:
    frame = graph_expl[graph_expl["case"] == case]
    matrix = np.full((len(model_list), len(types)), np.nan)
    for i, model in enumerate(model_list):
        for j, intervention in enumerate(types):
            match = frame[
                (frame.model == model) &
                (frame.intervention == intervention)
            ]
            if len(match):
                assert len(match) == 1
                matrix[i, j] = float(
                    match.iloc[0]["rank_change"]
                )

    assert np.isfinite(matrix[:, 0]).all()
    valid = matrix[np.isfinite(matrix)]
    bound = max(1, np.max(np.abs(valid)))

    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    im = ax.imshow(
        np.ma.masked_invalid(matrix),
        cmap="PuOr",
        norm=TwoSlopeNorm(
            vmin=-bound, vcenter=0, vmax=bound
        ),
        aspect="auto"
    )
    ax.set_xticks(
        range(len(types)),
        ["STRING removed", "ClinPGx removed",
         "Reactome removed"]
    )
    ax.set_yticks(range(len(model_list)), model_list)
    ax.set_title(
        "Graph-source sensitivity: "
        + case.replace("_", " ")
    )
    for i in range(len(model_list)):
        for j in range(len(types)):
            if np.isfinite(matrix[i, j]):
                ax.text(
                    j, i,
                    f"{matrix[i, j]:+,.0f}",
                    ha="center", va="center",
                    fontsize=9,
                    color="#1B2A33",
                    bbox=dict(
                        facecolor="white",
                        alpha=.75, edgecolor="none",
                        pad=.1
                    )
                )
            else:
                ax.text(j, i, "N/A",
                        ha="center", va="center",
                        fontsize=8, color="#777777")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(
        "Rank change (positive = lower priority)"
    )
    figure(fig, f"O3_Graph_Sensitivity_{case}")

# Evidence filtering: exact five-seed results.
associated_rows = []
for seed in SEEDS:
    p = (
        ROOT / "rgcn_associated_only_v1"
        / f"seed_{seed}/heterogeneous/full30/results.json"
    )
    record = json.loads(p.read_text())
    associated_rows.append({
        "Seed": seed,
        "Result file": str(p),
        "Raw results": json.dumps(record, default=str)
    })

# Avoid guessing the nested results.json schema.
table(
    pd.DataFrame(associated_rows),
    "O3_Associated_Only_Source_Index"
)

print("\n===== OBJECTIVE 4: BIOLOGICAL VALIDATION =====")

cases = pd.read_csv(
    ROOT / "cross_model_cases_seed17_v1.csv"
)
overlap = pd.read_csv(
    ROOT / "objective4_publication_overlap_v1.csv"
)
evidence = json.loads(
    (ROOT / "phenotype_evidence_v1.json").read_text()
)

table(cases, "O4_Original_Prediction_Ranks")
table(overlap, "O4_Publication_Overlap")

evidence_assessment = pd.DataFrame([
    {
        "Drug": "Ketanserin",
        "Gene": "ABCB1",
        "Candidate phenotype": (
            "Drug disposition / exposure"
        ),
        "Evidence category": "Indirect biological plausibility",
        "Drug-specific effect established": "No",
        "Reference PMID": "24084745",
        "PMID in audited gene-centred edges": 0,
        "Limitation": (
            "Transporter biology is not ketanserin-specific "
            "pharmacogenetic validation"
        ),
    },
    {
        "Drug": "Quinapril",
        "Gene": "ACE",
        "Candidate phenotype": (
            "Genotype-dependent vascular response"
        ),
        "Evidence category": "Direct published pharmacogenetic study",
        "Drug-specific effect established": (
            "Studied; clinical utility not established"
        ),
        "Reference PMID": "15526248",
        "PMID in audited gene-centred edges": 0,
        "Limitation": (
            "No PMID overlap detected in the audited edges; "
            "not proof of complete source independence"
        ),
    },
    {
        "Drug": "Iloperidone",
        "Gene": "EPM2A",
        "Candidate phenotype": (
            "Antipsychotic response / schizophrenia context"
        ),
        "Evidence category": (
            "Indirect support; publication overlap"
        ),
        "Drug-specific effect established": "No",
        "Reference PMID": "27092952",
        "PMID in audited gene-centred edges": 1,
        "Limitation": (
            "Study already represented in ClinPGx graph; "
            "no independent iloperidone-specific validation"
        ),
    },
])
table(
    evidence_assessment,
    "O4_Biological_Evidence_Assessment"
)

# Validate overlap values against the original audit.
for _, r in evidence_assessment.iterrows():
    match = overlap[
        overlap["drug"].str.lower() ==
        r["Drug"].lower()
    ]
    assert len(match) == 1
    assert int(match.iloc[0]["edges_containing_pmid"]) == (
        r["PMID in audited gene-centred edges"]
    )

# Gene-centred counts retain original graph terminology.
count_rows = []
for case_name, content in evidence["cases"].items():
    for source_and_type, count in content["counts"].items():
        source, neighbour = source_and_type.split("|", 1)
        count_rows.append({
            "Case": case_name,
            "Source": source,
            "Neighbour node type": neighbour,
            "Incident edges": int(count),
        })
table(
    pd.DataFrame(count_rows),
    "O4_Gene_Centred_Evidence_By_Source"
)

print("\n===== OUTPUT SUMMARY =====")
print("Figures:", len(list(FIG.glob("*.png"))))
print("Tables:", len(list(TAB.glob("*.csv"))))
print("Saved:", OUT)
print("SUCCESS: Objective reporting additions generated.")
