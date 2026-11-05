from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd
import json

BASE = Path("artifacts/split_graphs/v5_cold_drug_targetmasked_v1")
SUP = Path("data/splits/v5_supervision_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
OUT = Path("reports/indirect_paths_label_comparison_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

OUT.mkdir(parents=True)
summary = []

for seed in [17, 29, 43, 71, 101]:
    edges = pd.read_csv(
        BASE / f"seed_{seed}" / "training_message_passing_edges.csv",
        dtype=str, keep_default_na=False
    )

    split = pd.read_csv(
        SPLITS / f"seed_{seed}.csv",
        dtype=str, keep_default_na=False
    )

    heldout = set(
        split.loc[
            split["split"].isin(["validation", "test"]),
            "node_key"
        ]
    )

    assert not (
        edges.node_a.isin(heldout)
        | edges.node_b.isin(heldout)
    ).any(), f"Held-out edge leakage: seed {seed}"

    context = edges[
        edges.source_database.eq("ClinPGx")
    ]

    adjacency = defaultdict(set)
    for a, b in zip(context.node_a, context.node_b):
        adjacency[a].add(b)
        adjacency[b].add(a)

    detail = []

    for label, filename in [
        ("positive", "train_positive.csv"),
        ("explicit_negative", "train_explicit_negative.csv")
    ]:
        pairs = pd.read_csv(
            SUP / f"seed_{seed}" / filename,
            dtype=str, keep_default_na=False
        )

        for drug, gene in zip(
            pairs.drug_node, pairs.gene_node
        ):
            shared = (
                adjacency.get(drug, set())
                & adjacency.get(gene, set())
            )

            detail.append({
                "seed": seed,
                "label": label,
                "drug_node": drug,
                "gene_node": gene,
                "has_two_hop_path": len(shared) > 0,
                "shared_intermediates": len(shared),
                "intermediate_node_keys": "|".join(sorted(shared))
            })

    detail = pd.DataFrame(detail)
    detail.to_csv(
        OUT / f"seed_{seed}_pair_details.csv",
        index=False
    )

    for label, group in detail.groupby("label"):
        n = len(group)
        with_paths = int(group.has_two_hop_path.sum())

        summary.append({
            "seed": seed,
            "label": label,
            "pairs": n,
            "pairs_with_two_hop_paths": with_paths,
            "percentage_with_paths": round(
                100 * with_paths / n, 2
            ) if n else None
        })

result = pd.DataFrame(summary)
result.to_csv(OUT / "summary.csv", index=False)

print("\n=== TWO-HOP PATHS BY TARGET LABEL ===")
print(result.to_string(index=False))
print("\nSUCCESS: Label comparison complete.")
print("No existing graph or supervision data modified.")
