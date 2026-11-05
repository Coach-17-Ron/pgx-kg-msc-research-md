from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

ROOT = Path("data/raw/clinpgx")
OUT = Path("data/processed/clinpgx_v1")
OUT.mkdir(parents=True, exist_ok=True)

source = ROOT / "relationships.tsv"

raw = pd.read_csv(
    source,
    sep="\t",
    dtype=str,
    keep_default_na=False,
)

required = {
    "Entity1_id", "Entity1_type",
    "Entity2_id", "Entity2_type",
    "Association", "Evidence", "PMIDs", "PK", "PD",
}
missing = required - set(raw.columns)
assert not missing, f"Missing source columns: {missing}"

forward = (
    raw["Entity1_type"].eq("Chemical") &
    raw["Entity2_type"].eq("Gene")
)
reverse = (
    raw["Entity1_type"].eq("Gene") &
    raw["Entity2_type"].eq("Chemical")
)

evidence = raw.loc[forward | reverse].copy()

evidence["drug_id"] = evidence["Entity1_id"].where(
    forward.loc[evidence.index],
    evidence["Entity2_id"],
)
evidence["gene_id"] = evidence["Entity2_id"].where(
    forward.loc[evidence.index],
    evidence["Entity1_id"],
)
evidence["direction"] = (
    evidence["Entity1_type"] + "_to_" +
    evidence["Entity2_type"]
)

evidence["association"] = (
    evidence["Association"].str.strip().str.lower()
)

assert evidence["drug_id"].str.strip().ne("").all()
assert evidence["gene_id"].str.strip().ne("").all()

allowed = {"associated", "not associated", "ambiguous"}
assert set(evidence["association"]) <= allowed, (
    "Unexpected association status encountered"
)

grouped = evidence.groupby(
    ["drug_id", "gene_id"],
    sort=True,
)

# Exactly two records and both directions for each pair.
assert grouped.size().eq(2).all(), (
    "Unexpected duplicate count for at least one pair"
)
assert grouped["direction"].nunique().eq(2).all(), (
    "Some pairs lack reciprocal source records"
)
assert grouped["association"].nunique().eq(1).all(), (
    "Conflicting association labels detected"
)

# Preserve evidence differences rather than silently choosing
# one reciprocal record.
comparison_columns = [
    "Evidence", "PMIDs", "PK", "PD"
]
mismatch_counts = {
    col: int(grouped[col].nunique().gt(1).sum())
    for col in comparison_columns
}

labels = grouped.agg(
    association=("association", "first"),
    source_record_count=("association", "size"),
).reset_index()

# Assign a stable identifier independent of row number.
labels["pair_id"] = labels.apply(
    lambda row: hashlib.sha256(
        (row["drug_id"] + "|" + row["gene_id"]).encode()
    ).hexdigest()[:20],
    axis=1,
)

labels = labels[
    ["pair_id", "drug_id", "gene_id",
     "association", "source_record_count"]
].sort_values(["drug_id", "gene_id"])

evidence = evidence.sort_values(
    ["drug_id", "gene_id", "direction"]
)

assert len(labels) == 6733
assert len(evidence) == 13466
assert labels["pair_id"].is_unique

expected = {
    "associated": 5612,
    "ambiguous": 826,
    "not associated": 295,
}
assert labels["association"].value_counts().to_dict() == expected

labels_path = OUT / "drug_gene_labels.csv"
evidence_path = OUT / "drug_gene_evidence.csv"

for path in (labels_path, evidence_path):
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. Do not silently overwrite "
            "a versioned evidence dataset."
        )

labels.to_csv(labels_path, index=False)
evidence.to_csv(evidence_path, index=False)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {
    "dataset_version": "clinpgx_v1",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "source_file": str(source),
    "source_sha256": sha256(source),
    "source_release": "UNVERIFIED",
    "unique_drug_gene_pairs": len(labels),
    "source_relationship_records": len(evidence),
    "association_counts": expected,
    "reciprocal_evidence_mismatch_pair_counts":
        mismatch_counts,
    "label_file_sha256": sha256(labels_path),
    "evidence_file_sha256": sha256(evidence_path),
}

manifest_path = OUT / "drug_gene_label_manifest.json"
manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

print("\n=== CANONICAL LABEL DATASET ===")
print("Unique pairs:", len(labels))
print("Evidence records:", len(evidence))
print("\nAssociation states:")
print(labels["association"].value_counts().to_string())
print("\nReciprocal evidence mismatches:")
print(json.dumps(mismatch_counts, indent=2))
print("\nFiles:")
print(labels_path)
print(evidence_path)
print(manifest_path)
print("\nSUCCESS: ClinPGx v1 label layer constructed.")
