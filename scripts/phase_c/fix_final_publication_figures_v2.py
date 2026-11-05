from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "publication_figures_corrected_v2"
assert not OUT.exists(), f"Already exists: {OUT}"
OUT.mkdir(parents=True)

SEEDS = [17, 29, 43, 71, 101]
MODELS = ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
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
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

def save(fig, name):
    fig.savefig(OUT / (name + ".png"),
                dpi=400, bbox_inches="tight")
    fig.savefig(OUT / (name + ".pdf"),
                bbox_inches="tight")
    fig.savefig(OUT / (name + ".svg"),
                bbox_inches="tight")
    plt.close(fig)
    print("Saved:", name, flush=True)

def ckpt_path(model, seed):
    if model == "MLP":
        p = f"molecular_matched_v1/seed_{seed}"
    elif model in ("GCN", "GraphSAGE"):
        arch = "gcn" if model == "GCN" else "sage"
        p = f"string_gnn_v1/seed_{seed}/{arch}/string/full30"
    else:
        folder = {
            "RGCN": "rgcn_v1",
            "RGAT": "rgat_blocks8_v1",
            "HGT": "hgt_v1",
        }[model]
        p = f"{folder}/seed_{seed}/heterogeneous/full30"
    return ROOT / p / "best_checkpoint.pt"

def checkpoint_mrr(path):
    ckpt = torch.load(path, map_location="cpu",
                      weights_only=False)
    return float(ckpt["validation_metrics"]["MRR"])

test = pd.read_csv(
    ROOT / "final_test_evaluation_v1/per_seed_metrics.csv"
)

assert len(test) == 30
assert not test.duplicated(["model", "seed"]).any()
assert set(test["model"]) == set(MODELS)
assert set(test["seed"]) == set(SEEDS)

# Exact validation MRR from saved checkpoints.
val = {
    model: np.mean([
        checkpoint_mrr(ckpt_path(model, seed))
        for seed in SEEDS
    ])
    for model in MODELS
}
tst = test.groupby("model")["MRR"].mean().to_dict()

# FIGURE A: Validation versus test.
# No overlapping labels; numerical results belong in the table.
fig, ax = plt.subplots(figsize=(7.6, 4.8))

for model in MODELS:
    ax.plot(
        [0, 1],
        [val[model], tst[model]],
        color=COLORS[model],
        linewidth=2,
        marker="o",
        markersize=6,
        label=model
    )

ax.set_xticks([0, 1], ["Validation", "Held-out test"])
ax.set_xlim(-0.12, 1.12)
ax.set_ylabel("Mean reciprocal rank (MRR)")
ax.set_title("Validation and held-out test performance")
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.legend(frameon=False, loc="center left",
          bbox_to_anchor=(1.02, 0.5))
fig.tight_layout()
save(fig, "Figure_A_Validation_vs_Test_MRR")

# FIGURE B: Seed-level test MRR.
# Seeds are categorical partitions, not a continuous time series.
fig, ax = plt.subplots(figsize=(8.3, 5))

x = np.arange(len(SEEDS))
for model in MODELS:
    part = (
        test[test["model"] == model]
        .set_index("seed").loc[SEEDS]
    )
    ax.plot(
        x, part["MRR"].to_numpy(),
        color=COLORS[model],
        linewidth=1.8,
        marker="o",
        markersize=5.5,
        label=model
    )

ax.set_xticks(x, [str(s) for s in SEEDS])
ax.set_xlabel("Drug-disjoint split seed")
ax.set_ylabel("Held-out test MRR")
ax.set_title("Test performance across five drug-disjoint splits")
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.legend(frameon=False, loc="center left",
          bbox_to_anchor=(1.02, 0.5))
fig.tight_layout()
save(fig, "Figure_B_Test_MRR_By_Seed")

# FIGURE C: Source ablation from actual matched checkpoints.
# Delta = ablated - full, calculated separately for each seed.
conditions = [
    ("Without ClinPGx", "without_ClinPGx"),
    ("Without STRING", "without_STRING"),
    ("Without Reactome", "without_Reactome")
]

rows = []
for label, folder in conditions:
    for seed in SEEDS:
        full = checkpoint_mrr(ckpt_path("RGCN", seed))
        ablated_path = (
            ROOT / "rgcn_source_ablation_v1"
            / folder / f"seed_{seed}"
            / "heterogeneous/full30/best_checkpoint.pt"
        )
        ablated = checkpoint_mrr(ablated_path)
        rows.append({
            "Condition": label,
            "Seed": seed,
            "Delta_MRR": ablated - full
        })

ablation = pd.DataFrame(rows)
ablation.to_csv(
    OUT / "Table_RGCN_Paired_Source_Ablation.csv",
    index=False
)

summary = (
    ablation.groupby("Condition", sort=False)["Delta_MRR"]
    .agg(["mean", "std"])
    .reset_index()
)
summary.to_csv(
    OUT / "Table_RGCN_Paired_Source_Ablation_Summary.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7.8, 4.8))
positions = np.arange(len(summary))
source_colors = ["#A8432B", "#397EA3", "#8B6BA8"]

ax.axvline(0, color="#454545", linewidth=1)
ax.errorbar(
    summary["mean"], positions,
    xerr=summary["std"],
    fmt="none",
    ecolor="#343434",
    capsize=4,
    linewidth=1.2,
    zorder=2
)
ax.scatter(
    summary["mean"], positions,
    c=source_colors, s=85, zorder=3
)

ax.set_yticks(positions, summary["Condition"])
ax.invert_yaxis()
ax.set_xlabel("ΔMRR (source removed minus full graph)")
ax.set_title("Paired RGCN biological-source ablations")
ax.grid(axis="x", linestyle="--", alpha=0.25)

# Numeric values appear in the accompanying table,
# so no value labels can overlap error bars.
fig.tight_layout()
save(fig, "Figure_C_RGCN_Source_Ablation_Paired")

print("\nValidation MRR:")
for model in MODELS:
    print(f"{model:10s}: {val[model]:.6f}")

print("\nSource ablation summary:")
print(summary.to_string(index=False))

print("\nSUCCESS. Figures saved to:", OUT)
