from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path("artifacts/phase_c")
TAB = ROOT / "panel_figures_v1/tables"
TAB.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]
MODELS = ["MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
METRICS = ["MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10"]

def save(df, name):
    path = TAB / f"{name}.csv"
    if path.exists():
        print("PRESERVED:", path)
        return
    df.to_csv(path, index=False)
    print("CREATED:", path)

def checkpoint(model, seed):
    if model == "MLP":
        folder = f"molecular_matched_v1/seed_{seed}"
    elif model in ("GCN", "GraphSAGE"):
        arch = "gcn" if model == "GCN" else "sage"
        folder = f"string_gnn_v1/seed_{seed}/{arch}/string/full30"
    else:
        prefix = {
            "RGCN": "rgcn_v1",
            "RGAT": "rgat_blocks8_v1",
            "HGT": "hgt_v1",
        }[model]
        folder = f"{prefix}/seed_{seed}/heterogeneous/full30"
    return ROOT / folder / "best_checkpoint.pt"

def validation_mrr(model, seed):
    ck = torch.load(
        checkpoint(model, seed),
        map_location="cpu",
        weights_only=False
    )
    return float(ck["validation_metrics"]["MRR"])

# 1. Node counts from the established graph inventory.
nodes = pd.DataFrame({
    "Entity type": [
        "Chemical", "Disease", "Gene",
        "Haplotype", "Pathway", "Variant"
    ],
    "Count": [1341, 564, 4555, 595, 2092, 3280]
})
assert nodes["Count"].sum() == 12427
save(nodes, "O1_Node_Counts")

# 2. Previously documented partition-specific edge counts.
edges = pd.DataFrame({
    "Seed": SEEDS,
    "Directed edges": [183758, 181762, 188462, 184988, 182942]
})
save(edges, "O1_Graph_Size_Across_Seeds")

# 3. Complete held-out test summary.
test = pd.read_csv(
    ROOT / "final_test_evaluation_v1/per_seed_metrics.csv"
)

assert len(test) == 30
assert not test.duplicated(["model", "seed"]).any()
assert set(test.model) == set(MODELS)
assert set(test.seed) == set(SEEDS)

missing = set(METRICS) - set(test.columns)
assert not missing, f"Missing metrics: {missing}"

rows = []
for model in MODELS:
    subset = test[test.model == model]
    row = {"Model": model}
    for metric in METRICS:
        row[f"{metric}_Mean"] = subset[metric].mean()
        row[f"{metric}_SD"] = subset[metric].std(ddof=1)
    row["Validation_MRR_Mean"] = np.mean([
        validation_mrr(model, seed) for seed in SEEDS
    ])
    rows.append(row)

save(
    pd.DataFrame(rows),
    "O2_Heldout_Performance_Summary"
)

# 4. Five-seed paired source ablations.
ablation_rows = []

for seed in SEEDS:
    full = validation_mrr("RGCN", seed)

    for label, key in [
        ("Without ClinPGx", "without_ClinPGx"),
        ("Without STRING", "without_STRING"),
        ("Without Reactome", "without_Reactome"),
    ]:
        path = (
            ROOT / "rgcn_source_ablation_v1"
            / key / f"seed_{seed}"
            / "heterogeneous/full30/best_checkpoint.pt"
        )
        ck = torch.load(
            path, map_location="cpu", weights_only=False
        )
        ablated = float(ck["validation_metrics"]["MRR"])

        ablation_rows.append({
            "Seed": seed,
            "Condition": label,
            "Full_MRR": full,
            "Ablated_MRR": ablated,
            "Delta_MRR": ablated - full,
        })

ab = pd.DataFrame(ablation_rows)
assert len(ab) == 15
save(ab, "O3_RGCN_Source_Ablation_Per_Seed")

# 5. Previously documented seed-17 selected cases.
# These are illustrative perturbations, not five-seed averages.
cases = {
    "Ketanserin–ABCB1": {
        "baseline": [1, 1, 1, 1, 1],
        "fp": [5, 7, 7, 4, 9],
        "desc": [1, 1, 1, 1, 1],
    },
    "Quinapril–ACE": {
        "baseline": [4, 13, 1, 6, 6],
        "fp": [13, 18, 8, 18, 20],
        "desc": [5, 14, 1, 6, 6],
    },
    "Iloperidone–EPM2A": {
        "baseline": [63, 208, 3, 14, 6],
        "fp": [32, 45, 54, 46, 20],
        "desc": [108, 326, 4, 18, 9],
    },
}

gnns = ["GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"]
case_rows = []

for case, result in cases.items():
    for i, model in enumerate(gnns):
        baseline = result["baseline"][i]
        no_fp = result["fp"][i]
        no_desc = result["desc"][i]

        case_rows.append({
            "Case": case,
            "Model": model,
            "Baseline_Rank": baseline,
            "No_Fingerprints_Rank": no_fp,
            "No_Descriptors_Rank": no_desc,
            "Delta_No_Fingerprints": no_fp - baseline,
            "Delta_No_Descriptors": no_desc - baseline,
        })

save(
    pd.DataFrame(case_rows),
    "O3_Molecular_Perturbations_Seed17_Cases"
)

# 6. Previously audited publication-overlap counts.
# These are not independent biological validation.
overlap = pd.DataFrame({
    "Case": [
        "Ketanserin–ABCB1",
        "Quinapril–ACE",
        "Iloperidone–EPM2A",
    ],
    "Publication_PMID": [24084745, 15526248, 27092952],
    "Incident_ClinPGx_Edges": [95, 40, 1],
    "Edges_Citing_Publication": [0, 0, 1],
})

save(overlap, "O4_Publication_Overlap")

print("\nSUCCESS: Required publication-panel inputs available.")
