from pathlib import Path
import json
import pandas as pd

BASE = Path("data/processed")
ORIGINAL = BASE / "v5_molecular_eligibility_v1/chemical_inventory.csv"
LATEST = BASE / "v5_smiles_recovery_pubchem_v1/chemical_inventory_with_recovery.csv"
LABELS = BASE / "clinpgx_v1/drug_gene_labels.csv"
OUT = Path("reports/recovered_molecular_cohort_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

old = pd.read_csv(ORIGINAL, dtype=str, keep_default_na=False)
new = pd.read_csv(LATEST, dtype=str, keep_default_na=False)
labels = pd.read_csv(LABELS, dtype=str, keep_default_na=False)

assert old.source_id.is_unique
assert new.source_id.is_unique
assert set(old.source_id) == set(new.source_id)
assert len(old) == len(new) == 1341

counts = (
    labels.groupby(["drug_id", "association"])
    .size()
    .unstack(fill_value=0)
)

for name in ["associated", "ambiguous", "not associated"]:
    if name not in counts:
        counts[name] = 0

counts = counts.reset_index()

df = new.merge(
    counts,
    left_on="source_id",
    right_on="drug_id",
    how="left",
    validate="one_to_one"
)

for name in ["associated", "ambiguous", "not associated"]:
    df[name] = (
        pd.to_numeric(df[name], errors="coerce")
        .fillna(0).astype(int)
    )

old_status = old.set_index("source_id")["smiles_status"]
df["original_smiles_status"] = df.source_id.map(old_status)

df["newly_recovered"] = (
    df.original_smiles_status.eq("missing")
    & df.smiles_status.eq("valid")
)

df["has_positive_target"] = df.associated.gt(0)
df["has_valid_structure"] = df.smiles_status.eq("valid")

df["is_drug_class"] = df.Type.str.split(",").map(
    lambda terms: "Drug Class" in [x.strip() for x in terms]
)

df["fragment_count_numeric"] = pd.to_numeric(
    df.num_fragments, errors="coerce"
)

df["single_fragment"] = df.fragment_count_numeric.eq(1)

df["primary_screening_candidate"] = (
    df.has_valid_structure
    & df.single_fragment
    & ~df.is_drug_class
    & df.has_positive_target
)

# Review duplicate chemical structures before grouping splits.
valid = df[df.has_valid_structure].copy()
dup = valid[
    valid.duplicated("canonical_smiles", keep=False)
].sort_values("canonical_smiles")

# Identify recovered molecules and their target coverage.
recovered = df[df.newly_recovered].copy()

OUT.mkdir(parents=True)

df.to_csv(OUT / "updated_cohort.csv", index=False)
recovered.to_csv(OUT / "recovered_drugs_review.csv", index=False)
dup.to_csv(OUT / "duplicate_structures_review.csv", index=False)

summary = {
    "total_chemicals": len(df),
    "original_valid_smiles": int(old.smiles_status.eq("valid").sum()),
    "current_valid_smiles": int(df.has_valid_structure.sum()),
    "newly_recovered": int(df.newly_recovered.sum()),
    "newly_recovered_with_positive_targets": int(
        (df.newly_recovered & df.has_positive_target).sum()
    ),
    "all_positive_label_drugs": int(df.has_positive_target.sum()),
    "valid_structure_positive_label_drugs": int(
        (df.has_valid_structure & df.has_positive_target).sum()
    ),
    "primary_screening_candidates": int(
        df.primary_screening_candidate.sum()
    ),
    "primary_candidate_positive_pairs": int(
        df.loc[df.primary_screening_candidate, "associated"].sum()
    ),
    "duplicate_structure_rows": len(dup),
    "recovered_provenance_counts": {
        str(k): int(v)
        for k, v in recovered.smiles_provenance.value_counts().items()
    },
    "note": (
        "Screening only. Recovered structures remain provisional. "
        "No train/validation/test split has been created."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== UPDATED MOLECULAR COHORT ===")
print(json.dumps(summary, indent=2))

print("\n=== RECOVERED DRUG TYPES ===")
print(recovered.Type.value_counts().to_string())

print("\n=== PROVENANCE ===")
print(recovered.smiles_provenance.value_counts().to_string())

print("\nSUCCESS: Recovery and cohort audit completed.")
