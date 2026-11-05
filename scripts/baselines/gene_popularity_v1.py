from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

ROOT = Path("data/splits/v5_supervision_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
SEEDS = [17, 29, 43, 71, 101]

candidates = pd.read_csv(
    ROOT / "candidate_genes.csv", dtype=str
)["gene_node"].tolist()

assert len(candidates) == 1717
assert len(set(candidates)) == 1717

results = []

for seed in SEEDS:
    folder = ROOT / f"seed_{seed}"

    train = pd.read_csv(
        folder / "train_positive.csv", dtype=str
    )
    val = pd.read_csv(
        folder / "validation_positive.csv", dtype=str
    )
    split = pd.read_csv(
        SPLITS / f"seed_{seed}.csv", dtype=str
    )

    counts = Counter(train["gene_node"])

    # Stable deterministic tie-breaking.
    ranking = sorted(
        candidates,
        key=lambda g: (-counts[g], g)
    )

    ranks = {
        gene: i + 1
        for i, gene in enumerate(ranking)
    }

    val_drugs = set(
        split.loc[
            split["split"] == "validation",
            "node_key"
        ]
    )

    positive_groups = val.groupby("drug_node")["gene_node"]
    grouped = {
        drug: set(genes)
        for drug, genes in positive_groups
    }

    assert set(grouped) == val_drugs, (
        "Validation contains drugs without positive labels"
    )

    mrr = []
    hits1 = []
    hits5 = []
    hits10 = []
    recall10 = []

    for drug in sorted(val_drugs):
        positives = grouped[drug]
        positive_ranks = [ranks[g] for g in positives]

        best = min(positive_ranks)

        mrr.append(1.0 / best)
        hits1.append(float(best <= 1))
        hits5.append(float(best <= 5))
        hits10.append(float(best <= 10))

        recall10.append(
            sum(r <= 10 for r in positive_ranks)
            / len(positives)
        )

    unseen = sum(
        counts[g] == 0
        for g in val["gene_node"]
    )

    results.append({
        "seed": seed,
        "validation_drugs": len(val_drugs),
        "validation_positives": len(val),
        "train_seen_genes": len(counts),
        "unseen_positive_pairs": unseen,
        "unseen_positive_fraction": unseen / len(val),
        "MRR": np.mean(mrr),
        "Hits@1": np.mean(hits1),
        "Hits@5": np.mean(hits5),
        "Hits@10": np.mean(hits10),
        "Recall@10": np.mean(recall10),
    })

df = pd.DataFrame(results)

print("\n=== GENE POPULARITY BASELINE ===")
print(df.to_string(index=False, float_format="%.4f"))

print("\n=== ACROSS-SEED SUMMARY ===")

for metric in ["MRR", "Hits@1", "Hits@5",
               "Hits@10", "Recall@10"]:
    print(
        f"{metric}: "
        f"{df[metric].mean():.4f} ± "
        f"{df[metric].std(ddof=1):.4f}"
    )

print("\nValidation only: test partitions not evaluated.")
print("SUCCESS: Gene-popularity baseline completed.")
