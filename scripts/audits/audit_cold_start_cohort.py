from pathlib import Path
import json
import pandas as pd

INV = Path(
    "data/processed/v5_molecular_eligibility_v1/"
    "chemical_inventory.csv"
)
LABELS = Path(
    "data/processed/clinpgx_v1/drug_gene_labels.csv"
)
OUT = Path("reports/cold_start_cohort_v1")

if OUT.exists():
    raise FileExistsError(f"Output already exists: {OUT}")

chem = pd.read_csv(INV, dtype=str, keep_default_na=False)
labels = pd.read_csv(LABELS, dtype=str, keep_default_na=False)

assert chem["source_id"].is_unique
assert labels[["drug_id", "gene_id"]].duplicated().sum() == 0

print("=== ASSOCIATION LABELS ===")
print(labels["association"].value_counts().to_string())

labels["drug_node"] = "Chemical:" + labels["drug_id"]
labels["gene_node"] = "Gene:" + labels["gene_id"]

# All label rows should refer to graph chemicals.
assert set(labels["drug_node"]).issubset(set(chem["node_key"]))

counts = (
    labels.pivot_table(
        index="drug_id",
        columns="association",
        values="pair_id",
        aggfunc="count",
        fill_value=0
    )
    .reset_index()
)

# Keep original category names visible.
for category in ["associated", "ambiguous", "not associated"]:
    if category not in counts.columns:
        counts[category] = 0

counts["known_pairs"] = (
    counts["associated"]
    + counts["ambiguous"]
    + counts["not associated"]
)

cohort = chem.merge(
    counts,
    left_on="source_id",
    right_on="drug_id",
    how="left",
    validate="one_to_one"
)

for col in [
    "associated", "ambiguous",
    "not associated", "known_pairs"
]:
    cohort[col] = (
        pd.to_numeric(cohort[col], errors="coerce")
        .fillna(0)
        .astype(int)
    )

cohort["valid_molecule"] = (
    cohort["smiles_status"] == "valid"
)

cohort["is_drug_class"] = (
    cohort["Type"].str.contains(
        r"(^|,\s*)Drug Class($|,)",
        regex=True
    )
)

cohort["is_multifragment"] = (
    cohort["has_multiple_fragments"]
    .str.lower().eq("true")
)

# A conservative screening cohort.
# These are NOT final train/test assignments.
cohort["primary_candidate"] = (
    cohort["valid_molecule"]
    & ~cohort["is_drug_class"]
    & ~cohort["is_multifragment"]
    & cohort["associated"].gt(0)
)

# Same molecular structure must remain in one split.
structure_counts = (
    cohort.loc[cohort["valid_molecule"]]
    .groupby("canonical_smiles")["node_key"]
    .nunique()
)

duplicate_smiles = set(
    structure_counts[structure_counts > 1].index
)

cohort["duplicate_structure_group"] = (
    cohort["canonical_smiles"].isin(duplicate_smiles)
    & cohort["valid_molecule"]
)

OUT.mkdir(parents=True)

cohort.to_csv(
    OUT / "drug_cohort_audit.csv",
    index=False
)

summary = {
    "graph_chemicals": len(cohort),
    "drugs_with_any_target_labels": int(
        cohort["known_pairs"].gt(0).sum()
    ),
    "drugs_with_positive_targets": int(
        cohort["associated"].gt(0).sum()
    ),
    "valid_smiles_with_positive_targets": int(
        (
            cohort["valid_molecule"]
            & cohort["associated"].gt(0)
        ).sum()
    ),
    "primary_screening_candidates": int(
        cohort["primary_candidate"].sum()
    ),
    "primary_candidate_positive_pairs": int(
        cohort.loc[
            cohort["primary_candidate"], "associated"
        ].sum()
    ),
    "duplicate_structure_candidate_rows": int(
        cohort["duplicate_structure_group"].sum()
    ),
    "multifragment_molecules": int(
        cohort["is_multifragment"].sum()
    ),
    "note": (
        "Exploratory eligibility audit only. "
        "No drug-disjoint splits created."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== COLD-START COHORT AUDIT ===")
print(json.dumps(summary, indent=2))

print("\n=== PRIMARY CANDIDATES BY CHEMICAL TYPE ===")
print(
    cohort.loc[
        cohort["primary_candidate"], "Type"
    ].value_counts().to_string()
)

print("\n=== POSITIVE ASSOCIATIONS PER CANDIDATE DRUG ===")
print(
    cohort.loc[
        cohort["primary_candidate"], "associated"
    ].describe().to_string()
)

print("\nSUCCESS: Eligibility audit completed.")
