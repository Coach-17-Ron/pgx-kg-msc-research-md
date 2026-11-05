from pathlib import Path
import json
import pandas as pd

RAW = Path("data/raw/clinpgx")
OUT = Path("data/processed/clinpgx_v1")
OUT.mkdir(parents=True, exist_ok=True)

def load(name):
    return pd.read_csv(
        RAW / name,
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

r = load("relationships.tsv")

catalogues = [
    ("Chemical", "chemicals.tsv",
     "PharmGKB Accession Id", "Name"),
    ("Gene", "genes.tsv",
     "PharmGKB Accession Id", "Name"),
    ("Disease", "phenotypes.tsv",
     "PharmGKB Accession Id", "Name"),
    ("Variant", "variants.tsv",
     "Variant ID", "Variant Name"),
]

# Collect each relationship endpoint.
left = r[
    ["Entity1_id", "Entity1_name", "Entity1_type"]
].copy()
left.columns = ["entity_id", "name", "entity_type"]

right = r[
    ["Entity2_id", "Entity2_name", "Entity2_type"]
].copy()
right.columns = ["entity_id", "name", "entity_type"]

endpoints = pd.concat([left, right], ignore_index=True)

for col in endpoints.columns:
    endpoints[col] = endpoints[col].str.strip()

assert endpoints["entity_id"].ne("").all()
assert endpoints["entity_type"].ne("").all()

# Detect inconsistent names assigned to the same typed ID.
name_counts = (
    endpoints.groupby(["entity_type", "entity_id"])["name"]
    .nunique()
)

print("=== NAME CONSISTENCY ===")
print(
    "Typed IDs with multiple relationship names:",
    int(name_counts.gt(1).sum())
)

registry = (
    endpoints.groupby(["entity_type", "entity_id"], as_index=False)
    .agg(
        relationship_name=("name", "first"),
        relationship_endpoint_count=("name", "size"),
    )
)

registry["entity_key"] = (
    registry["entity_type"] + ":" + registry["entity_id"]
)

registry["catalogue_present"] = False
registry["catalogue_name"] = ""
registry["catalogue_source"] = ""

for entity_type, filename, id_col, name_col in catalogues:
    table = load(filename)
    assert id_col in table.columns
    assert name_col in table.columns

    table[id_col] = table[id_col].str.strip()
    assert table[id_col].ne("").all()
    assert not table[id_col].duplicated().any(), (
        f"Duplicate catalogue IDs in {filename}"
    )

    mapping = table.set_index(id_col)[name_col].to_dict()
    mask = registry["entity_type"].eq(entity_type)

    registry.loc[mask, "catalogue_name"] = (
        registry.loc[mask, "entity_id"]
        .map(mapping)
        .fillna("")
    )

    registry.loc[mask, "catalogue_present"] = (
        registry.loc[mask, "entity_id"].isin(mapping)
    )

    registry.loc[mask, "catalogue_source"] = filename

# A second registry for all catalogue entities, including those
# not referenced in relationships, is important for expansion.
all_catalogue = []

for entity_type, filename, id_col, name_col in catalogues:
    table = load(filename)
    subset = table[[id_col, name_col]].copy()
    subset.columns = ["entity_id", "name"]
    subset["entity_type"] = entity_type
    subset["source_file"] = filename
    all_catalogue.append(subset)

catalogue_registry = pd.concat(
    all_catalogue, ignore_index=True
)

catalogue_registry["entity_key"] = (
    catalogue_registry["entity_type"] + ":" +
    catalogue_registry["entity_id"]
)

assert registry["entity_key"].is_unique
assert catalogue_registry["entity_key"].is_unique

registry = registry.sort_values(
    ["entity_type", "entity_id"]
)
catalogue_registry = catalogue_registry.sort_values(
    ["entity_type", "entity_id"]
)

registry.to_csv(
    OUT / "relationship_entity_registry.csv",
    index=False
)
catalogue_registry.to_csv(
    OUT / "catalogue_entity_registry.csv",
    index=False
)

print("\n=== RELATIONSHIP ENTITY TYPES ===")
print(
    registry.groupby("entity_type")
    .agg(
        unique_entities=("entity_id", "nunique"),
        in_catalogue=("catalogue_present", "sum"),
    )
    .to_string()
)

missing = registry.loc[
    ~registry["catalogue_present"]
].copy()

missing.to_csv(
    OUT / "unresolved_relationship_entities.csv",
    index=False
)

print("\n=== UNRESOLVED ENTITIES BY TYPE ===")
print(
    missing["entity_type"]
    .value_counts()
    .to_string()
)

print("\n=== EXAMPLES ===")
print(
    missing[
        ["entity_type", "entity_id", "relationship_name"]
    ].head(20).to_string(index=False)
)

summary = {
    "relationship_entities": len(registry),
    "catalogue_entities": len(catalogue_registry),
    "unresolved_relationship_entities": len(missing),
    "unresolved_by_type": {
        str(k): int(v)
        for k, v in missing["entity_type"]
        .value_counts().items()
    },
}

(OUT / "entity_registry_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nSUCCESS: Entity registry audit completed.")
