from pathlib import Path
import pandas as pd

RAW = Path("data/raw/clinpgx")
OUT = Path("reports/entity_resolution")
OUT.mkdir(parents=True, exist_ok=True)

r = pd.read_csv(
    RAW / "relationships.tsv",
    sep="\t",
    dtype=str,
    keep_default_na=False
)

missing = pd.read_csv(
    "data/processed/clinpgx_v1/"
    "unresolved_relationship_entities.csv",
    dtype=str,
    keep_default_na=False
)

left = r.rename(columns={
    "Entity1_id": "entity_id",
    "Entity1_name": "entity_name",
    "Entity1_type": "entity_type",
    "Entity2_type": "other_type",
})

right = r.rename(columns={
    "Entity2_id": "entity_id",
    "Entity2_name": "entity_name",
    "Entity2_type": "entity_type",
    "Entity1_type": "other_type",
})

cols = [
    "entity_id", "entity_name", "entity_type",
    "other_type", "Association", "Evidence"
]

endpoints = pd.concat(
    [left[cols], right[cols]],
    ignore_index=True
)

endpoints = endpoints.merge(
    missing[["entity_type", "entity_id"]],
    on=["entity_type", "entity_id"],
    how="inner",
    validate="many_to_one",
)

# Count unique evidence records at entity level.
# Reciprocal source rows are not treated as independent
# drug-gene prediction labels.
summary = (
    endpoints.groupby(
        ["entity_type", "entity_id"],
        as_index=False
    )
    .agg(
        names=("entity_name", lambda x: " | ".join(
            sorted(set(x))
        )),
        endpoint_records=("entity_id", "size"),
        association_states=("Association", lambda x: " | ".join(
            sorted(set(x))
        )),
        evidence_types=("Evidence", lambda x: " | ".join(
            sorted(set(x))
        )),
        connected_entity_types=("other_type", lambda x: " | ".join(
            sorted(set(x))
        )),
    )
)

summary = summary.sort_values(
    ["entity_type", "endpoint_records"],
    ascending=[True, False]
)

summary.to_csv(
    OUT / "unmatched_entity_evidence.csv",
    index=False
)

print("=== UNMATCHED ENTITY EVIDENCE ===")

for entity_type, group in summary.groupby("entity_type"):
    print(f"\n{entity_type}: {len(group)}")
    print(
        group[
            ["entity_id", "names", "endpoint_records",
             "connected_entity_types"]
        ].head(8).to_string(index=False)
    )

# Inspect all names associated with each typed ID,
# including records that have a catalogue match.
all_endpoints = pd.concat(
    [left[cols], right[cols]],
    ignore_index=True
)

name_sets = (
    all_endpoints.groupby(
        ["entity_type", "entity_id"]
    )["entity_name"]
    .agg(lambda x: sorted(set(x)))
)

inconsistent = name_sets[
    name_sets.map(len) > 1
].reset_index(name="observed_names")

inconsistent["observed_names"] = (
    inconsistent["observed_names"]
    .map(lambda x: " | ".join(x))
)

inconsistent.to_csv(
    OUT / "multiple_names_per_id.csv",
    index=False
)

print("\n=== MULTIPLE NAMES PER TYPED ID ===")
print("Count:", len(inconsistent))
print(inconsistent.head(20).to_string(index=False))

# Explicitly count how the 114 missing variants
# connect to the rest of the graph.
variant = endpoints[
    endpoints["entity_type"] == "Variant"
]

print("\n=== UNMATCHED VARIANT CONNECTIONS ===")
print(
    variant["other_type"]
    .value_counts()
    .to_string()
)

print("\nSaved to:", OUT.resolve())
