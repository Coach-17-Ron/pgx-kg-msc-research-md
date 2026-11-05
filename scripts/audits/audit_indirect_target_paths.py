from pathlib import Path
from collections import defaultdict, Counter
import json
import pandas as pd

BASE = Path("artifacts/split_graphs/v5_cold_drug_targetmasked_v1")
SUP = Path("data/splits/v5_supervision_v1")
GRAPH = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
OUT = Path("reports/indirect_target_paths_v1")

if OUT.exists():
    raise FileExistsError(f"Output exists: {OUT}")

nodes = pd.read_csv(
    GRAPH / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

node_type = dict(zip(nodes.node_key, nodes.node_type))
OUT.mkdir(parents=True)

summaries = []

for seed in [17, 29, 43, 71, 101]:
    edges = pd.read_csv(
        BASE / f"seed_{seed}" / "training_message_passing_edges.csv",
        dtype=str,
        keep_default_na=False
    )

    positives = pd.read_csv(
        SUP / f"seed_{seed}" / "train_positive.csv",
        dtype=str,
        keep_default_na=False
    )

    # Record neighbours reached through ClinPGx evidence.
    # An undirected adjacency is used only for path auditing.
    adjacency = defaultdict(set)

    context = edges[
        edges.source_database.eq("ClinPGx")
    ]

    for a, b in zip(context.node_a, context.node_b):
        adjacency[a].add(b)
        adjacency[b].add(a)

    rows = []
    intermediate_counts = Counter()

    for drug, gene in zip(
        positives.drug_node,
        positives.gene_node
    ):
        shared = adjacency.get(drug, set()) & adjacency.get(gene, set())

        by_type = Counter(
            node_type.get(n, "Unknown")
            for n in shared
        )

        intermediate_counts.update(by_type)

        rows.append({
            "drug_node": drug,
            "gene_node": gene,
            "shared_intermediate_count": len(shared),
            "variant_paths": by_type.get("Variant", 0),
            "haplotype_paths": by_type.get("Haplotype", 0),
            "disease_paths": by_type.get("Disease", 0),
            "other_paths": sum(
                count for kind, count in by_type.items()
                if kind not in {
                    "Variant", "Haplotype", "Disease"
                }
            ),
        })

    result = pd.DataFrame(rows)

    seed_dir = OUT / f"seed_{seed}"
    seed_dir.mkdir()

    result.to_csv(
        seed_dir / "positive_pair_indirect_paths.csv",
        index=False
    )

    summary = {
        "seed": seed,
        "train_positive_pairs": len(result),
        "pairs_with_two_hop_clinpgx_paths": int(
            result.shared_intermediate_count.gt(0).sum()
        ),
        "pairs_with_variant_paths": int(
            result.variant_paths.gt(0).sum()
        ),
        "pairs_with_haplotype_paths": int(
            result.haplotype_paths.gt(0).sum()
        ),
        "pairs_with_disease_paths": int(
            result.disease_paths.gt(0).sum()
        ),
        "total_shared_intermediates_by_type": dict(
            intermediate_counts
        ),
    }

    (seed_dir / "audit.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    summaries.append(summary)

report = pd.DataFrame([
    {
        k: v for k, v in item.items()
        if k != "total_shared_intermediates_by_type"
    }
    for item in summaries
])

report.to_csv(OUT / "summary.csv", index=False)

print("\n=== INDIRECT CLINPGX TARGET PATHS ===")
print(report.to_string(index=False))
print("\nSUCCESS: Indirect path audit complete.")
print("No graph or label files modified.")
