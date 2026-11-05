from pathlib import Path
from collections import defaultdict
import pandas as pd

SEED = 17

GRAPH = Path(
    "artifacts/split_graphs/"
    "v5_cold_drug_targetmasked_v1"
)

SUP = Path("data/splits/v5_supervision_v1")
OUT = Path("reports/indirect_evidence_trace_v1")

if OUT.exists():
    raise FileExistsError(f"Output already exists: {OUT}")

edges = pd.read_csv(
    GRAPH / f"seed_{SEED}" /
    "training_message_passing_edges.csv",
    dtype=str, keep_default_na=False
)

context = edges[
    edges.source_database.eq("ClinPGx")
].copy()

# Index both endpoint orientations for path auditing.
neighbours = defaultdict(lambda: defaultdict(list))

for row in context.to_dict("records"):
    a, b = row["node_a"], row["node_b"]
    neighbours[a][b].append(row)
    neighbours[b][a].append(row)

records = []

for label, filename in [
    ("associated", "train_positive.csv"),
    ("not_associated", "train_explicit_negative.csv"),
]:
    pairs = pd.read_csv(
        SUP / f"seed_{SEED}" / filename,
        dtype=str, keep_default_na=False
    )

    for drug, gene in zip(
        pairs.drug_node, pairs.gene_node
    ):
        shared = (
            set(neighbours.get(drug, {}))
            & set(neighbours.get(gene, {}))
        )

        for middle in sorted(shared):
            for first in neighbours[drug][middle]:
                for second in neighbours[gene][middle]:
                    records.append({
                        "target_label": label,
                        "drug": drug,
                        "gene": gene,
                        "intermediate": middle,
                        "drug_side_edge_id": first["edge_id"],
                        "gene_side_edge_id": second["edge_id"],
                        "drug_side_relation": first.get(
                            "relation_family", ""
                        ),
                        "gene_side_relation": second.get(
                            "relation_family", ""
                        ),
                        "drug_side_source_relation": first.get(
                            "source_relation", ""
                        ),
                        "gene_side_source_relation": second.get(
                            "source_relation", ""
                        ),
                        "drug_side_evidence": first.get(
                            "Evidence", ""
                        ),
                        "gene_side_evidence": second.get(
                            "Evidence", ""
                        ),
                        "drug_side_pmids": first.get(
                            "PMIDs", ""
                        ),
                        "gene_side_pmids": second.get(
                            "PMIDs", ""
                        ),
                    })

OUT.mkdir(parents=True)

columns = [
    "target_label", "drug", "gene", "intermediate",
    "drug_side_edge_id", "gene_side_edge_id",
    "drug_side_relation", "gene_side_relation",
    "drug_side_source_relation",
    "gene_side_source_relation",
    "drug_side_evidence", "gene_side_evidence",
    "drug_side_pmids", "gene_side_pmids",
]

result = pd.DataFrame(records, columns=columns)

result.to_csv(
    OUT / "seed_17_evidence_paths.csv",
    index=False
)

# Inspectable sample, balanced by label where possible.
samples = []
for label, group in result.groupby("target_label"):
    samples.append(group.head(15))

sample = (
    pd.concat(samples, ignore_index=True)
    if samples else result.copy()
)

sample.to_csv(
    OUT / "seed_17_review_sample.csv",
    index=False
)

print("=== EVIDENCE PROVENANCE TRACE ===")
print("Two-hop evidence-path records:", len(result))
print("Unique target pairs with paths:",
      result[["drug", "gene"]].drop_duplicates().shape[0])
print("Path records by label:")
print(result.target_label.value_counts().to_string())
print("\nSaved:", OUT)
print("No existing graph files modified.")
