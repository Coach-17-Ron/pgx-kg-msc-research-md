from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "publication_figures_corrected_v3"
assert not OUT.exists(), f"Output exists: {OUT}"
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

def checkpoint(model, seed):
    if model == "MLP":
        folder = f"molecular_matched_v1/seed_{seed}"
    elif model in ("GCN", "GraphSAGE"):
        architecture = "gcn" if model == "GCN" else "sage"
        folder = (
            f"string_gnn_v1/seed_{seed}/"
            f"{architecture}/string/full30"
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

validation = {}

for model in MODELS:
    values = []
    for seed in SEEDS:
        ckpt = torch.load(
            checkpoint(model, seed),
            map_location="cpu",
            weights_only=False,
        )
        values.append(float(ckpt["validation_metrics"]["MRR"]))
    validation[model] = np.mean(values)

test = pd.read_csv(
    ROOT / "final_test_evaluation_v1/per_seed_metrics.csv"
)
test_means = test.groupby("model")["MRR"].mean()

table = pd.DataFrame({
    "Model": MODELS,
    "Validation MRR": [validation[m] for m in MODELS],
    "Held-out test MRR": [test_means[m] for m in MODELS],
})
table["Difference"] = (
    table["Held-out test MRR"] - table["Validation MRR"]
)

table.to_csv(OUT / "Figure3_Exact_MRR_Values.csv", index=False)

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

# Horizontal paired-dot plot:
# Each row belongs to one model.
fig, ax = plt.subplots(figsize=(8.2, 4.8))

y = np.arange(len(MODELS))

for i, model in enumerate(MODELS):
    v = validation[model]
    t = float(test_means[model])

    ax.plot(
        [t, v], [i, i],
        color=COLORS[model],
        linewidth=2,
        alpha=0.85,
        zorder=2,
    )

    ax.scatter(
        v, i,
        color=COLORS[model],
        marker="o",
        s=85,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )

    ax.scatter(
        t, i,
        color=COLORS[model],
        marker="s",
        s=75,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )

ax.set_yticks(y, MODELS)
ax.invert_yaxis()
ax.set_xlabel("Mean reciprocal rank (MRR)")
ax.set_title("Validation and held-out test performance")
ax.grid(axis="x", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)

from matplotlib.lines import Line2D
legend = [
    Line2D([0], [0], marker="o", color="none",
           markerfacecolor="#555555", markersize=8,
           label="Validation"),
    Line2D([0], [0], marker="s", color="none",
           markerfacecolor="#555555", markersize=8,
           label="Held-out test"),
]
ax.legend(handles=legend, frameon=False, loc="lower right")

fig.tight_layout()

base = OUT / "Figure_3_Validation_vs_Test_MRR"

fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight")
fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
plt.close(fig)

print("\n=== FIGURE 3 CORRECTED ===")
print(table.round(4).to_string(index=False))
print("\nSaved to:", OUT)
print("SUCCESS")
