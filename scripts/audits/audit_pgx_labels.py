from pathlib import Path
import pandas as pd

ROOT = Path.home() / "MLPKGA007_MSC_clean" / "data"
OUT = Path("reports/clinpgx_source_audit")
OUT.mkdir(parents=True, exist_ok=True)

def load(name):
    return pd.read_csv(
        ROOT / name,
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

r = load("relationships.tsv")
chemicals = load("chemicals.tsv")
genes = load("genes.tsv")

mask = (
    ((r.Entity1_type == "Chemical") & (r.Entity2_type == "Gene"))
    |
    ((r.Entity1_type == "Gene") & (r.Entity2_type == "Chemical"))
)

dg = r.loc[mask].copy()

chemical_first = dg.Entity1_type.eq("Chemical")

dg["drug_id"] = (
    dg.Entity1_id.where(chemical_first, dg.Entity2_id)
)

dg["gene_id"] = (
    dg.Entity2_id.where(chemical_first, dg.Entity1_id)
)

dg["direction"] = chemical_first.map({
    True: "Chemical_to_Gene",
    False: "Gene_to_Chemical"
})

print("\n=== 1. RECORD ORIENTATIONS ===")
print(dg.direction.value_counts().to_string())

print("\n=== 2. RECORDS PER UNIQUE PAIR ===")

pair_counts = (
    dg.groupby(["drug_id", "gene_id"])
    .size()
    .value_counts()
    .sort_index()
)

print(pair_counts.to_string())

print("\n=== 3. RECIPROCAL DIRECTION COVERAGE ===")

orientations = (
    dg.groupby(["drug_id", "gene_id"])["direction"]
    .nunique()
)

print("Pairs with both directions:", int((orientations == 2).sum()))
print("Pairs with one direction:", int((orientations == 1).sum()))

print("\n=== 4. ASSOCIATION STATE CONSISTENCY ===")

status_count = (
    dg.groupby(["drug_id", "gene_id"])["Association"]
    .nunique()
)

print("Pairs with conflicting statuses:", int((status_count > 1).sum()))

print("\n=== 5. PER-DRUG LABEL COVERAGE ===")

unique = dg.drop_duplicates(
    ["drug_id", "gene_id", "Association"]
)

matrix = pd.crosstab(
    unique.drug_id,
    unique.Association
)

for col in ["associated", "not associated", "ambiguous"]:
    if col not in matrix:
        matrix[col] = 0

print("Drugs with at least one positive:",
      int((matrix["associated"] > 0).sum()))

print("Drugs with at least one explicit non-association:",
      int((matrix["not associated"] > 0).sum()))

print("Drugs with both:",
      int((
          (matrix["associated"] > 0) &
          (matrix["not associated"] > 0)
      ).sum()))

print("\nPositive pairs per drug:")
print(matrix["associated"].describe(
    percentiles=[.25, .5, .75, .9, .95, .99]
).to_string())

matrix.to_csv(OUT / "per_drug_label_counts.csv")

print("\n=== 6. UNMAPPED PGx GENES ===")

gene_ids = set(genes["PharmGKB Accession Id"])
missing = sorted(set(dg.gene_id) - gene_ids)

print("Missing gene IDs:", missing)

if missing:
    print(
        dg[dg.gene_id.isin(missing)][
            ["gene_id", "drug_id", "Entity1_name",
             "Entity2_name", "Evidence", "Association"]
        ].drop_duplicates().to_string(index=False)
    )

print("\n=== 7. CHEMICAL TYPES IN SUPERVISED PAIRS ===")

meta = chemicals[
    ["PharmGKB Accession Id", "Name", "Type", "SMILES"]
].rename(columns={"PharmGKB Accession Id": "drug_id"})

meta["has_smiles"] = meta.SMILES.str.strip().ne("")

drug_stats = matrix.reset_index().merge(
    meta, on="drug_id", how="left", validate="one_to_one"
)

summary = drug_stats.groupby("Type", dropna=False).agg(
    drugs=("drug_id", "nunique"),
    positive_pairs=("associated", "sum"),
    explicit_negative_pairs=("not associated", "sum"),
    drugs_with_smiles=("has_smiles", "sum")
).sort_values("positive_pairs", ascending=False)

print(summary.to_string())
summary.to_csv(OUT / "drug_type_label_coverage.csv")

print("\n=== 8. DUPLICATE EVIDENCE EXAMPLES ===")

examples = (
    dg.groupby(["drug_id", "gene_id"])
    .filter(lambda x: len(x) > 2)
)

print("Pairs with more than two evidence records:",
      examples[["drug_id", "gene_id"]].drop_duplicates().shape[0])

if not examples.empty:
    print(examples[
        ["drug_id", "gene_id", "direction",
         "Evidence", "Association", "PMIDs"]
    ].head(12).to_string(index=False))

print("\nAUDIT COMPLETE")
