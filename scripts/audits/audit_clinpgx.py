from pathlib import Path
import pandas as pd

OLD = Path.home() / "MLPKGA007_MSC_clean" / "data"
OUT = Path("reports/clinpgx_source_audit")
OUT.mkdir(parents=True, exist_ok=True)

def load(name):
    return pd.read_csv(
        OLD / name,
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )

chemicals = load("chemicals.tsv")
genes = load("genes.tsv")
relationships = load("relationships.tsv")
variants = load("variants.tsv")

print("\n=== 1. RELATIONSHIP ENTITY TYPE PAIRS ===")

r = relationships.copy()

r["type_pair"] = r.apply(
    lambda row: " | ".join(
        sorted([row["Entity1_type"], row["Entity2_type"]])
    ),
    axis=1,
)

type_counts = (
    r.groupby("type_pair")
    .size()
    .reset_index(name="records")
    .sort_values("records", ascending=False)
)

print(type_counts.to_string(index=False))
type_counts.to_csv(OUT / "relationship_type_counts.csv", index=False)

print("\n=== 2. ASSOCIATION STATUS ===")

association_counts = (
    r.groupby("Association")
    .size()
    .reset_index(name="records")
    .sort_values("records", ascending=False)
)

print(association_counts.to_string(index=False))
association_counts.to_csv(
    OUT / "association_counts.csv", index=False
)

print("\n=== 3. EVIDENCE TYPES ===")

evidence_counts = (
    r.groupby("Evidence")
    .size()
    .reset_index(name="records")
    .sort_values("records", ascending=False)
)

print(evidence_counts.head(30).to_string(index=False))
evidence_counts.to_csv(OUT / "evidence_counts.csv", index=False)

print("\n=== 4. CHEMICAL-GENE RELATIONSHIPS ===")

mask = (
    (
        (r["Entity1_type"] == "Chemical")
        & (r["Entity2_type"] == "Gene")
    )
    |
    (
        (r["Entity1_type"] == "Gene")
        & (r["Entity2_type"] == "Chemical")
    )
)

dg = r.loc[mask].copy()

dg["drug_id"] = dg.apply(
    lambda x: (
        x["Entity1_id"]
        if x["Entity1_type"] == "Chemical"
        else x["Entity2_id"]
    ),
    axis=1,
)

dg["gene_id"] = dg.apply(
    lambda x: (
        x["Entity1_id"]
        if x["Entity1_type"] == "Gene"
        else x["Entity2_id"]
    ),
    axis=1,
)

print("Relationship records:", len(dg))
print("Unique drugs:", dg["drug_id"].nunique())
print("Unique genes:", dg["gene_id"].nunique())

pair_status = (
    dg.groupby(["drug_id", "gene_id"])
    .agg(
        statuses=(
            "Association",
            lambda x: "|".join(sorted(set(x)))
        ),
        records=("Association", "size"),
    )
    .reset_index()
)

print("Unique drug-gene pairs:", len(pair_status))

status_summary = (
    pair_status.groupby("statuses")
    .size()
    .reset_index(name="unique_pairs")
    .sort_values("unique_pairs", ascending=False)
)

print("\nPAIR-LEVEL ASSOCIATION STATUS:")
print(status_summary.to_string(index=False))

conflicts = pair_status[
    pair_status["statuses"].str.contains("|", regex=False)
]

print("\nPairs with multiple association states:", len(conflicts))
print(
    "Pairs with multiple relationship records:",
    int((pair_status["records"] > 1).sum())
)

dg.to_csv(OUT / "drug_gene_evidence_records.csv", index=False)
pair_status.to_csv(OUT / "drug_gene_pair_status.csv", index=False)
status_summary.to_csv(
    OUT / "drug_gene_status_summary.csv", index=False
)

print("\n=== 5. DRUG MOLECULAR COVERAGE ===")

chemical_info = chemicals[
    ["PharmGKB Accession Id", "Type", "SMILES"]
].rename(
    columns={"PharmGKB Accession Id": "drug_id"}
).copy()

chemical_info["has_smiles"] = (
    chemical_info["SMILES"].str.strip() != ""
)

drug_ids = set(dg["drug_id"])

covered = chemical_info[
    chemical_info["drug_id"].isin(drug_ids)
]

print("PGx drugs found in chemical table:", len(covered))
print("With non-empty SMILES:", int(covered["has_smiles"].sum()))
print(
    "Without SMILES:",
    int((~covered["has_smiles"]).sum())
)

print("\nCHEMICAL TYPES AMONG PGx DRUGS:")
print(covered["Type"].value_counts().head(20).to_string())

print(
    "Drug IDs missing from chemical table:",
    len(drug_ids - set(chemical_info["drug_id"]))
)

print("\n=== 6. GENE IDENTIFIER COVERAGE ===")

gene_info = genes.rename(
    columns={"PharmGKB Accession Id": "gene_id"}
)

pgx_gene_info = gene_info[
    gene_info["gene_id"].isin(set(dg["gene_id"]))
]

print("PGx genes found in gene table:", len(pgx_gene_info))

for column in ["NCBI Gene ID", "HGNC ID", "Ensembl Id"]:
    count = (
        pgx_gene_info[column].str.strip() != ""
    ).sum()

    print(f"{column}: {count}/{len(pgx_gene_info)}")

print(
    "Gene IDs missing from gene table:",
    len(set(dg["gene_id"]) - set(gene_info["gene_id"]))
)

print("\n=== 7. VARIANT MAPPING ===")

print("Variant records:", len(variants))

gene_mapping = variants["Gene IDs"].str.strip()

print("With gene IDs:", int((gene_mapping != "").sum()))
print("Without gene IDs:", int((gene_mapping == "").sum()))

print("\n=== AUDIT COMPLETE ===")
print("Reports written to:", OUT.resolve())
