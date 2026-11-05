from pathlib import Path
import pandas as pd
import re
import json

ROOT = Path(".")
OUT = Path("artifacts/phase_c/objective4_resolve_cases_v3")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]

CASES = [
    ("Ketanserin", "ABCB1"),
    ("Quinapril", "ACE"),
    ("Iloperidone", "EPM2A"),
]

def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def clean_node(x, prefix):
    value = str(x).strip()
    if value.startswith(prefix + ":"):
        return value
    return ""

# ----------------------------------------------------
# 1. Authoritative curated association universe
# ----------------------------------------------------

labels = pd.read_csv(
    "data/processed/clinpgx_v1/drug_gene_labels.csv",
    dtype=str,
    keep_default_na=False
)

assert not labels.duplicated(
    ["drug_id", "gene_id"]
).any()

print("\n=== COMPLETE CURATED LABELS ===")
print(labels.association.value_counts())
print("Total:", len(labels))

label_lookup = labels.set_index(
    ["drug_id", "gene_id"]
)["association"].to_dict()

# ----------------------------------------------------
# 2. Saved case-study predictions
# ----------------------------------------------------

rank_file = Path(
    "artifacts/phase_c/dissertation_outputs_final_v1/"
    "tables/O4_Table1_Selected_Drug_Gene_Rankings.csv"
)

ranks = pd.read_csv(
    rank_file, dtype=str, keep_default_na=False
)

assert {
    "selection", "drug_node", "gene_node"
} <= set(ranks.columns)

unique_pairs = ranks[
    ["selection", "drug_node", "gene_node"]
].drop_duplicates()

print("\n=== ORIGINAL SELECTED CASE PAIRS ===")
print(unique_pairs.to_string(index=False))

# ----------------------------------------------------
# 3. Original case-to-gene identifier mapping
# ----------------------------------------------------

overlap = pd.read_csv(
    "artifacts/phase_c/objective4_publication_overlap_v1.csv",
    dtype=str,
    keep_default_na=False
)

assert {
    "drug", "gene", "gene_key"
} <= set(overlap.columns)

# ----------------------------------------------------
# 4. Graph node metadata
# ----------------------------------------------------

nodes = pd.read_csv(
    "artifacts/graphs/clinpgx_string_reactome_ddi_v1/"
    "nodes.csv",
    dtype=str,
    keep_default_na=False
)

assert "node_key" in nodes.columns

node_lookup = nodes.set_index("node_key")

def node_metadata(node_key):
    if node_key not in node_lookup.index:
        return ""

    row = node_lookup.loc[node_key]

    if isinstance(row, pd.DataFrame):
        return json.dumps(
            row.to_dict(orient="records"),
            ensure_ascii=False
        )

    return json.dumps(
        row.to_dict(),
        ensure_ascii=False
    )

# ----------------------------------------------------
# 5. Build supervision partition lookup
# ----------------------------------------------------

partition_lookup = {}

for seed in SEEDS:
    for split in ("train", "validation", "test"):
        path = Path(
            f"data/splits/v5_supervision_v1/"
            f"seed_{seed}/{split}_positive.csv"
        )

        df = pd.read_csv(
            path, dtype=str, keep_default_na=False
        )

        for row in df.itertuples(index=False):
            key = (seed, row.drug_id, row.gene_id)

            assert key not in partition_lookup
            partition_lookup[key] = split

# ----------------------------------------------------
# 6. Resolve and audit the selected cases
# ----------------------------------------------------

results = []

for drug, gene in CASES:

    match = overlap[
        overlap.drug.map(norm).eq(norm(drug))
        & overlap.gene.map(norm).eq(norm(gene))
    ]

    assert len(match) == 1, (
        "Missing/ambiguous publication case",
        drug, gene
    )

    gene_node = match.iloc[0]["gene_key"]

    selected = unique_pairs[
        unique_pairs.gene_node.eq(gene_node)
    ]

    print("\n" + "=" * 65)
    print("CASE:", drug, gene)
    print("Expected gene node:", gene_node)

    if len(selected) != 1:
        print("UNRESOLVED: matching selected pairs:", len(selected))

        results.append({
            "Drug": drug,
            "Gene": gene,
            "Status": "GENE_TO_CASE_MAPPING_UNRESOLVED"
        })
        continue

    record = selected.iloc[0]
    drug_node = clean_node(
        record["drug_node"], "Chemical"
    )

    assert drug_node

    chemical_metadata = node_metadata(drug_node)
    gene_metadata = node_metadata(gene_node)

    # A matching gene does not alone prove the drug name.
    # Verify against source metadata when the name is available.
    drug_name_verified = (
        norm(drug) in norm(chemical_metadata)
    )

    print("Selection:", record["selection"])
    print("Drug node:", drug_node)
    print("Gene node:", gene_node)
    print("Drug metadata:", chemical_metadata[:700])
    print("Gene metadata:", gene_metadata[:700])
    print("Drug name verified:", drug_name_verified)

    did = drug_node.split(":", 1)[1]
    gid = gene_node.split(":", 1)[1]

    curated_state = label_lookup.get(
        (did, gid),
        "ABSENT_FROM_COMPLETE_CURATED_LABELS"
    )

    print("Curated association state:", curated_state)

    for seed in SEEDS:

        partition = partition_lookup.get(
            (seed, did, gid),
            "NOT_IN_SUPERVISED_POSITIVES"
        )

        result = {
            "Drug": drug,
            "Gene": gene,
            "Selection": record["selection"],
            "Drug node": drug_node,
            "Gene node": gene_node,
            "Drug name verified from metadata":
                drug_name_verified,
            "Curated association state": curated_state,
            "Seed": seed,
            "Supervision partition": partition,
            "Novelty assessment": (
                "NOT_NOVEL_IN_CURATED_DATA"
                if curated_state !=
                "ABSENT_FROM_COMPLETE_CURATED_LABELS"
                else "UNANNOTATED_IN_CURRENT_CLINPGX_LABELS"
            ),
            "Verification caveat": (
                "Canonical drug name needs source verification"
                if not drug_name_verified else
                "Mapped chemical name matches metadata"
            )
        }

        results.append(result)

        print(
            f"Seed {seed}: {partition}"
        )

# ----------------------------------------------------
# 7. Save the audit
# ----------------------------------------------------

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUT / "O4_Resolved_Curated_Status.csv",
    index=False
)

print("\n=== FINAL OBJECTIVE 4 CURATED STATUS ===")

display_cols = [
    "Drug", "Gene", "Drug node", "Gene node",
    "Curated association state", "Seed",
    "Supervision partition"
]

existing = [
    c for c in display_cols
    if c in result_df.columns
]

print(
    result_df[existing].to_string(index=False)
)

print("\nSaved:", OUT / "O4_Resolved_Curated_Status.csv")
print("SUCCESS: Read-only novelty and partition audit complete")
