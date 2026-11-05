from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "objective3_final_evidence_v1"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]
GNN = ["GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]

COLORS = {
    "MLP": "#7A858B",
    "GCN": "#13262F",
    "GraphSAGE": "#397EA3",
    "RGCN": "#1F7A70",
    "RGAT": "#A8432B",
    "HGT": "#8B6BA8",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=400 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=.2
        )
    plt.close(fig)
    print("SAVED FIGURE:", name, flush=True)

def panel(ax, letter):
    ax.text(
        -0.10, 1.05, letter,
        transform=ax.transAxes,
        fontweight="bold", fontsize=13,
        ha="right", va="bottom"
    )

def ckpt_mrr(path):
    assert path.is_file(), f"Missing checkpoint: {path}"
    ckpt = torch.load(
        path, map_location="cpu", weights_only=False
    )
    value = float(ckpt["validation_metrics"]["MRR"])
    assert 0 <= value <= 1
    return value

def full_rgcn_path(seed):
    return (
        ROOT / "rgcn_v1" / f"seed_{seed}"
        / "heterogeneous/full30/best_checkpoint.pt"
    )

def associated_path(seed):
    return (
        ROOT / "rgcn_associated_only_v1"
        / f"seed_{seed}"
        / "heterogeneous/full30/best_checkpoint.pt"
    )

# ============================================================
# 1. GRAPH VS NO-GRAPH: FIVE-SEED EXPERIMENT
# ============================================================

graph_file = (
    ROOT / "dissertation_outputs_final_v1"
    / "tables/O3_Table1_Graph_Effect_Per_Seed.csv"
)

graph = pd.read_csv(graph_file)

required = {
    "Model", "Seed", "Full_MRR",
    "Ablated_MRR", "Delta_MRR"
}
assert required <= set(graph.columns)

graph = graph[graph["Model"].isin(GNN)].copy()

assert len(graph) == 25
assert not graph.duplicated(["Model", "Seed"]).any()

for model in GNN:
    assert set(graph.loc[
        graph.Model == model, "Seed"
    ]) == set(SEEDS)

# Preserve the sign convention in the original table.
# Determine whether Delta_MRR = full - ablated or reverse.
difference = (
    graph["Full_MRR"] - graph["Ablated_MRR"]
)

if np.allclose(graph["Delta_MRR"], difference, atol=1e-7):
    graph["Graph_Benefit_MRR"] = graph["Delta_MRR"]
elif np.allclose(graph["Delta_MRR"], -difference, atol=1e-7):
    graph["Graph_Benefit_MRR"] = -graph["Delta_MRR"]
else:
    raise ValueError(
        "Existing Delta_MRR does not match the full and "
        "ablated values. Check source table."
    )

summary = (
    graph.groupby("Model")["Graph_Benefit_MRR"]
    .agg(["mean", "std"])
    .reindex(GNN)
)

assert summary.notna().all().all()

graph.to_csv(
    TAB / "Graph_Effect_Five_Seeds.csv", index=False
)
summary.to_csv(
    TAB / "Graph_Effect_Mean_SD.csv"
)

fig, axes = plt.subplots(
    1, 2, figsize=(13.5, 5.0),
    layout="constrained"
)

ax = axes[0]
panel(ax, "A")

y = np.arange(len(GNN))
ax.axvline(0, color="#444444", linewidth=1)

for i, model in enumerate(GNN):
    ax.errorbar(
        summary.loc[model, "mean"], i,
        xerr=summary.loc[model, "std"],
        fmt="o",
        color=COLORS[model],
        markersize=8,
        capsize=5,
        elinewidth=1.5
    )

ax.set_yticks(y)
ax.set_yticklabels(GNN)
ax.invert_yaxis()
ax.set_xlabel("Validation MRR: full graph − no graph")
ax.set_title("Graph contribution across five splits")
ax.grid(axis="x", linestyle="--", alpha=.2)
ax.set_axisbelow(True)

ax = axes[1]
panel(ax, "B")

for model in GNN:
    d = graph[graph.Model == model].set_index("Seed").loc[SEEDS]
    ax.plot(
        range(len(SEEDS)),
        d["Graph_Benefit_MRR"],
        marker="o",
        color=COLORS[model],
        linewidth=1.7,
        markersize=5,
        label=model
    )

ax.axhline(0, color="#444444", linewidth=1)
ax.set_xticks(range(len(SEEDS)))
ax.set_xticklabels([str(s) for s in SEEDS])
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Validation MRR difference")
ax.set_title("Graph contribution by split")
ax.grid(axis="y", linestyle="--", alpha=.2)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(.5, -.2),
    ncol=3, frameon=False,
    fontsize=9
)

save(fig, "O3_Graph_vs_No_Graph_Five_Seeds")

# ============================================================
# 2. ASSOCIATED-ONLY CLINPGX: FIVE SEEDS
# ============================================================

rows = []

for seed in SEEDS:
    full = ckpt_mrr(full_rgcn_path(seed))
    associated = ckpt_mrr(associated_path(seed))

    rows.append({
        "Seed": seed,
        "Full_RGCN_MRR": full,
        "Associated_Only_MRR": associated,
        "Delta_MRR": associated - full,
    })

assoc = pd.DataFrame(rows)
assoc.to_csv(
    TAB / "RGCN_Associated_Only_Per_Seed.csv",
    index=False
)

delta_mean = assoc["Delta_MRR"].mean()
delta_sd = assoc["Delta_MRR"].std(ddof=1)

assoc_summary = pd.DataFrame([{
    "Model": "RGCN",
    "Comparison": "Associated-only minus full",
    "Mean_Delta_MRR": delta_mean,
    "SD_Delta_MRR": delta_sd,
    "Seeds": len(SEEDS),
}])

assoc_summary.to_csv(
    TAB / "RGCN_Associated_Only_Summary.csv",
    index=False
)

fig, axes = plt.subplots(
    1, 2, figsize=(12.5, 4.8),
    layout="constrained"
)

ax = axes[0]
panel(ax, "A")

x = np.arange(len(SEEDS))
width = .34

ax.bar(
    x - width/2,
    assoc["Full_RGCN_MRR"],
    width=width,
    color=COLORS["RGCN"],
    label="Full graph"
)
ax.bar(
    x + width/2,
    assoc["Associated_Only_MRR"],
    width=width,
    color="#397EA3",
    label="Associated-only ClinPGx"
)

ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in SEEDS])
ax.set_ylim(0, max(
    assoc["Full_RGCN_MRR"].max(),
    assoc["Associated_Only_MRR"].max()
) * 1.15)

ax.set_ylabel("Validation MRR")
ax.set_xlabel("Drug-disjoint split seed")
ax.set_title("RGCN evidence-filtering comparison")
ax.grid(axis="y", linestyle="--", alpha=.2)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9)

ax = axes[1]
panel(ax, "B")

ax.axhline(0, color="#555555", linewidth=1)
ax.bar(
    x, assoc["Delta_MRR"],
    color=[
        COLORS["RGCN"] if v >= 0 else "#A8432B"
        for v in assoc["Delta_MRR"]
    ],
    width=.6
)
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in SEEDS])
ax.set_ylabel("Associated-only − full MRR")
ax.set_xlabel("Drug-disjoint split seed")
ax.set_title(
    f"Paired mean ΔMRR = {delta_mean:+.4f} "
    f"(SD {delta_sd:.4f})"
)
ax.grid(axis="y", linestyle="--", alpha=.2)
ax.set_axisbelow(True)

span = max(
    .002,
    float(np.max(np.abs(assoc["Delta_MRR"])))
)
ax.set_ylim(
    min(-span*1.35, float(assoc["Delta_MRR"].min())*1.2),
    max(span*1.35, float(assoc["Delta_MRR"].max())*1.2)
)

save(fig, "O3_RGCN_Associated_Only_Five_Seeds")

# ============================================================
# 3. RGCN MOLECULAR RELIANCE: SOURCE JSON
# ============================================================

molecular_path = ROOT / "molecular_reliance_seed17_v1.json"
molecular = json.loads(molecular_path.read_text())

assert molecular["seed"] == 17
assert molecular["test_labels_accessed"] is False

metrics = molecular["metrics"]

def find_mrr(value):
    """Extract MRR without inventing an intermediate value."""
    if not isinstance(value, dict):
        raise ValueError(f"Expected dictionary: {value}")

    if "MRR" in value:
        return float(value["MRR"])

    if "validation_metrics" in value:
        return find_mrr(value["validation_metrics"])

    if "metrics" in value:
        return find_mrr(value["metrics"])

    raise KeyError(
        f"Cannot find MRR. Available keys: {list(value)}"
    )

conditions = [
    ("Original features", "original"),
    ("Fingerprints masked", "no_fingerprints"),
    ("Descriptors masked", "no_descriptors"),
]

molecular_rows = []

for label, key in conditions:
    value = find_mrr(metrics[key])
    assert 0 <= value <= 1

    molecular_rows.append({
        "Condition": label,
        "Validation_MRR": value,
        "Seed": 17,
        "Analysis": "Post-training input perturbation"
    })

mol = pd.DataFrame(molecular_rows)

mol.to_csv(
    TAB / "RGCN_Molecular_Reliance_Source_Verified.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(8.5, 4.8),
    layout="constrained"
)

y = np.arange(len(mol))
bars = ax.barh(
    y,
    mol["Validation_MRR"],
    color=[
        COLORS["RGCN"],
        "#A8432B",
        "#397EA3"
    ],
    height=.6
)

ax.set_yticks(y)
ax.set_yticklabels(mol["Condition"])
ax.invert_yaxis()

ax.set_xlim(
    0,
    mol["Validation_MRR"].max()*1.3
)

for b in bars:
    ax.text(
        b.get_width() + .012,
        b.get_y() + b.get_height()/2,
        f"{b.get_width():.4f}",
        va="center",
        fontsize=10
    )

ax.set_xlabel("Validation MRR")
ax.set_title(
    "RGCN sensitivity to molecular input groups\n"
    "Seed 17: post-training perturbation"
)
ax.grid(axis="x", linestyle="--", alpha=.2)
ax.set_axisbelow(True)

save(fig, "O3_RGCN_Molecular_Reliance_Seed17")

print("\n=== GRAPH CONTRIBUTION ===")
print(summary.round(5).to_string())

print("\n=== ASSOCIATED-ONLY CLINPGX ===")
print(assoc.round(5).to_string(index=False))
print(
    f"Paired mean ΔMRR = {delta_mean:+.6f}, "
    f"SD = {delta_sd:.6f}"
)

print("\n=== MOLECULAR RELIANCE ===")
print(mol.to_string(index=False))

print("\nSUCCESS")
print("Figures:", FIG)
print("Tables:", TAB)
