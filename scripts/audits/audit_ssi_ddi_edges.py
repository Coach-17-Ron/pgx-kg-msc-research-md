from pathlib import Path
import json
import pandas as pd

ROOT = Path("data/raw/ssi_ddi/source/data")
MATCH = Path(
    "reports/ssi_ddi_overlap/"
    "candidate_one_to_one_matches.csv"
)
OUT = Path("reports/ssi_ddi_edge_audit")
OUT.mkdir(parents=True, exist_ok=True)

matches = pd.read_csv(
    MATCH, dtype=str, keep_default_na=False
)

ddi = pd.read_csv(
    ROOT / "ddis.csv", dtype=str, keep_default_na=False
)

types = pd.read_csv(
    ROOT / "Interaction_information.csv",
    dtype=str, keep_default_na=False
)

assert matches["drug_id"].is_unique
assert matches["PharmGKB Accession Id"].is_unique

assert {"d1", "d2", "type", "split"}.issubset(ddi)
assert {"Interaction type", "Description"}.issubset(types)
assert types["Interaction type"].is_unique

drug_map = dict(zip(
    matches["drug_id"],
    matches["PharmGKB Accession Id"]
))

ddi["d1_mapped"] = ddi["d1"].isin(drug_map)
ddi["d2_mapped"] = ddi["d2"].isin(drug_map)

both = ddi[
    ddi["d1_mapped"] & ddi["d2_mapped"]
].copy()

one = ddi[
    ddi["d1_mapped"] ^ ddi["d2_mapped"]
].copy()

both["clinpgx_d1"] = both["d1"].map(drug_map)
both["clinpgx_d2"] = both["d2"].map(drug_map)

both = both.merge(
    types,
    left_on="type",
    right_on="Interaction type",
    how="left",
    validate="many_to_one",
    indicator=True
)

unknown_types = int(both["_merge"].ne("both").sum())

# Keep source ordering: DDI semantics may be directional.
directed_duplicates = int(
    both.duplicated(["d1", "d2", "type"]).sum()
)

reverse_pairs = set(zip(
    both["d2"], both["d1"], both["type"]
))
forward_pairs = set(zip(
    both["d1"], both["d2"], both["type"]
))

reverse_type_overlap = len(
    forward_pairs & reverse_pairs
)

source_splits = {
    str(k): int(v)
    for k, v in ddi["split"].value_counts().items()
}

summary = {
    "ssi_drugs_with_candidate_matches": len(drug_map),
    "source_ddi_rows": len(ddi),
    "rows_both_drugs_matched": len(both),
    "rows_exactly_one_drug_matched": len(one),
    "rows_neither_drug_matched": int(
        (~ddi["d1_mapped"] & ~ddi["d2_mapped"]).sum()
    ),
    "matched_ddi_types": int(both["type"].nunique()),
    "unknown_interaction_type_rows": unknown_types,
    "directed_duplicate_rows": directed_duplicates,
    "reverse_direction_same_type_overlap": reverse_type_overlap,
    "matched_unique_drugs": len(
        set(both["d1"]) | set(both["d2"])
    ),
    "source_splits": source_splits,
    "status": "candidate_identity_matches_only"
}

both.to_csv(
    OUT / "candidate_mapped_ddis.csv",
    index=False
)

summary_path = OUT / "summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== SSI-DDI EDGE AUDIT ===")
print(json.dumps(summary, indent=2))

print("\n=== INTERACTION TYPES IN MAPPED DDIs ===")
print(both["type"].value_counts().head(15).to_string())

print("\n=== CLINPGX CROSS-REFERENCE COLUMNS ===")
clin = pd.read_csv(
    "data/raw/clinpgx/chemicals.tsv",
    sep="\t", nrows=0
)
print([
    col for col in clin.columns
    if any(word in col.lower()
           for word in ["drugbank", "cross", "identifier"])
])

print("\nSaved:", OUT)
print("No V4 graph files modified.")
