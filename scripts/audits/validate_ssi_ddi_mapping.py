from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path("data/raw/ssi_ddi/source/data")
OUT = Path("reports/ssi_ddi_validation")
OUT.mkdir(parents=True, exist_ok=True)

matches = pd.read_csv(
    "reports/ssi_ddi_overlap/candidate_one_to_one_matches.csv",
    dtype=str, keep_default_na=False
)

ddis = pd.read_csv(
    ROOT / "ddis.csv",
    dtype=str, keep_default_na=False
)

types = pd.read_csv(
    ROOT / "Interaction_information.csv",
    dtype=str, keep_default_na=False
)

chem = pd.read_csv(
    "data/raw/clinpgx/chemicals.tsv",
    sep="\t",
    dtype=str,
    keep_default_na=False
)

# Inspect and normalise interaction-type identifiers.
ddis["type_clean"] = ddis["type"].str.strip()
types["type_clean"] = types["Interaction type"].str.strip()

assert types["type_clean"].is_unique

missing_types = ddis[
    ~ddis["type_clean"].isin(types["type_clean"])
].copy()

print("=== UNDOCUMENTED DDI TYPES ===")
print(
    missing_types["type_clean"]
    .value_counts()
    .to_string()
)

print("\n=== DOCUMENTED TYPE IDENTIFIERS ===")
print(sorted(types["type_clean"].unique()))

# Cross-reference corroboration.
xref = chem[[
    "PharmGKB Accession Id",
    "Cross-references",
    "Name"
]].copy()

matches = matches.merge(
    xref,
    on="PharmGKB Accession Id",
    how="left",
    suffixes=("", "_catalogue"),
    validate="many_to_one"
)

def extract_drugbank_ids(value):
    return sorted(set(
        re.findall(
            r"\bDB\d{5}\b",
            str(value),
            flags=re.I
        )
    ))

matches["drugbank_ids_in_crossrefs"] = (
    matches["Cross-references"]
    .map(extract_drugbank_ids)
)

def classify(row):
    ids = set(row["drugbank_ids_in_crossrefs"])
    drug = row["drug_id"]

    if not ids:
        return "no_drugbank_crossref"

    if drug in ids:
        return "drugbank_id_confirmed"

    return "drugbank_id_conflict"

matches["identity_status"] = matches.apply(
    classify, axis=1
)

matches["drugbank_ids_in_crossrefs"] = (
    matches["drugbank_ids_in_crossrefs"]
    .map(lambda ids: "|".join(ids))
)

matches.to_csv(
    OUT / "drug_identity_review.csv",
    index=False
)

missing_types.to_csv(
    OUT / "undocumented_type_rows.csv",
    index=False
)

print("\n=== IDENTITY EVIDENCE ===")
print(
    matches["identity_status"]
    .value_counts()
    .to_string()
)

print("\n=== CONFLICT EXAMPLES ===")
conflicts = matches[
    matches["identity_status"] == "drugbank_id_conflict"
]

print(
    conflicts[[
        "drug_id",
        "PharmGKB Accession Id",
        "Name",
        "drugbank_ids_in_crossrefs"
    ]].head(15).to_string(index=False)
)

print("\n=== SOURCE DDI INTEGRITY ===")
print("Total rows:", len(ddis))
print(
    "Duplicate ordered drug-type triples:",
    int(ddis.duplicated(
        ["d1", "d2", "type_clean"]
    ).sum())
)
print(
    "Interaction types:",
    ddis["type_clean"].nunique()
)

summary = {
    "candidate_matches": len(matches),
    "identity_status_counts": (
        matches["identity_status"]
        .value_counts().to_dict()
    ),
    "undocumented_type_rows": len(missing_types),
    "undocumented_type_counts": (
        missing_types["type_clean"]
        .value_counts().to_dict()
    ),
    "source_unique_types": ddis["type_clean"].nunique(),
    "documented_types": types["type_clean"].nunique()
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\nSaved:", OUT)
print("No graph files modified.")
