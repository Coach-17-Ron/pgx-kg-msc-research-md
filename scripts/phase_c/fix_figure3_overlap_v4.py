from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "publication_figures_corrected_v4"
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

def checkpoint(model, seed):
    if model == "MLP":
        folder = f"molecular_matched_v1/seed_{seed}"
    elif model in ("GCN", "GraphSAGE"):
        architecture = "gcn" if model == "GCN" else "sage"
        folder = f"string_gnn_v1/seed_{seed}/{architecture}/string/full30"
    else:
        prefix = {
            "RGCN": "rgcn_v1",
            "RGAT": "rgat_blocks8_v1",
            "HGT": "hgt_v1",
        }[model]
        folder = f"{prefix}/seed_{seed}/heterogeneous/full30"
    return ROOT / folder / "best_checkpoint.pt"

def spread_positions(values, min_gap=0.0022):
    """
    Spread label y-positions so neighbouring labels do not overlap.
    Returns adjusted y positions in original order.
    """
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    sorted_vals = values[order].copy()

    adjusted = sorted_vals.copy()
    for i in range(1, len(adjusted)):
        if adjusted[i] - adjusted[i - 1] < min_gap:
            adjusted[i] = adjusted[i - 1] + min_gap

    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out

# -----------------------------
# Exact validation means
# -----------------------------
validation = {}
for model in MODELS:
    vals = []
    for seed in SEEDS:
        ckpt = torch.load(
            checkpoint(model, seed),
            map_location="cpu",
            weights_only=False
        )
        vals.append(float(ckpt["validation_metrics"]["MRR"]))
    validation[model] = np.mean(vals)

# -----------------------------
# Test means
# -----------------------------
test = pd.read_csv(ROOT / "final_test_evaluation_v1/per_seed_metrics.csv")
test_means = test.groupby("model")["MRR"].mean().to_dict()

# -----------------------------
# Table for record
# -----------------------------
table = pd.DataFrame({
    "Model": MODELS,
    "Validation MRR": [validation[m] for m in MODELS],
    "Held-out test MRR": [test_means[m] for m in MODELS],
})
table["Difference"] = table["Held-out test MRR"] - table["Validation MRR"]
table.to_csv(OUT / "Figure3_Exact_MRR_Values.csv", index=False)

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(8.6, 5.8))

x = [0, 1]
xlabels = ["Validation", "Held-out test"]

val_y = np.array([validation[m] for m in MODELS])
test_y = np.array([test_means[m] for m in MODELS])

val_label_y = spread_positions(val_y, min_gap=0.0023)
test_label_y = spread_positions(test_y, min_gap=0.0023)

for i, model in enumerate(MODELS):
    y1 = validation[model]
    y2 = test_means[model]
    color = COLORS[model]

    ax.plot(
        x, [y1, y2],
        marker="o",
        markersize=6.5,
        linewidth=2.0,
        color=color,
        label=model,
        zorder=3
    )

    # left-side label
    ax.annotate(
        f"{y1:.3f}",
        xy=(0, y1),
        xytext=(-18, (val_label_y[i] - y1) * 9000),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9,
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.2),
        clip_on=False
    )

    # right-side label
    ax.annotate(
        f"{y2:.3f}",
        xy=(1, y2),
        xytext=(18, (test_label_y[i] - y2) * 9000),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=9,
        color="black",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.2),
        clip_on=False
    )

ax.set_xticks(x)
ax.set_xticklabels(xlabels)
ax.set_ylabel("Mean reciprocal rank")
ax.set_title("Validation and held-out test performance")
ax.grid(axis="y", linestyle="--", alpha=0.35)

all_y = np.concatenate([val_y, test_y])
ymin = max(0.0, all_y.min() - 0.006)
ymax = all_y.max() + 0.006
ax.set_ylim(ymin, ymax)

# add extra horizontal room for outer labels
ax.set_xlim(-0.08, 1.12)

ax.legend(frameon=False, loc="upper right")

fig.tight_layout()
fig.savefig(OUT / "Figure_3_Validation_vs_Test_MRR_fixed_labels.png", dpi=400, bbox_inches="tight")
fig.savefig(OUT / "Figure_3_Validation_vs_Test_MRR_fixed_labels.pdf", bbox_inches="tight")
fig.savefig(OUT / "Figure_3_Validation_vs_Test_MRR_fixed_labels.svg", bbox_inches="tight")
plt.close(fig)

print("\n=== FIGURE 3 FIXED ===")
print(table.round(4).to_string(index=False))
print("\nSaved to:", OUT)
print("SUCCESS")
