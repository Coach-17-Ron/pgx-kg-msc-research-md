from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

RAW = Path("data/raw/clinpgx")
OUT = Path("artifacts/graphs/clinpgx_core_v1")
OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

r = pd.read_csv(
    RAW / "relationships.tsv",
    sep="\t",
    dtype=str,
    keep_default_na=False,
)

required = [
    "Entity1_id", "Entity1_name", "Entity1_type",
    "Entity2_id", "Entity2_name", "Entity2_type",
    "Evidence", "Association", "PK", "PD", "PMIDs",
]
assert set(required).issubset(r.columns)

# Preserve immutable source-row references.
r = r.copy()
r["source_row"] = range(1, len(r) + 1)

# Stable typed entity keys.
r["source_key"] = (
    r["Entity1_type"] + ":" + r["Entity1_id"]
)
r["target_key"] = (
    r["Entity2_type"] + ":" + r["Entity2_id"]
)

assert r["source_key"].str.strip().ne("").all()
assert r["target_key"].str.strip().ne("").all()

# Build node registry from both endpoint columns.
left = r[[
    "source_key", "Entity1_type",
    "Entity1_id", "Entity1_name"
]].copy()
left.columns = [
    "node_key", "node_type", "source_id", "name"
]

right = r[[
    "target_key", "Entity2_type",
    "Entity2_id", "Entity2_name"
]].copy()
right.columns = [
    "node_key", "node_type", "source_id", "name"
]

endpoints = pd.concat(
    [left, right],
    ignore_index=True,
)

nodes = (
    endpoints.groupby("node_key", as_index=False)
    .agg(
        node_type=("node_type", "first"),
        source_id=("source_id", "first"),
        display_name=("name", "first"),
        observed_name_count=("name", "nunique"),
    )
    .sort_values("node_key")
    .reset_index(drop=True)
)

assert nodes["node_key"].is_unique

# Attach catalogue status from the previous audit.
registry = pd.read_csv(
    "data/processed/clinpgx_v1/"
    "relationship_entity_registry.csv",
    dtype=str,
    keep_default_na=False,
)

registry = registry[[
    "entity_key",
    "catalogue_present",
    "catalogue_name",
    "catalogue_source",
]]

assert registry["entity_key"].is_unique

nodes = nodes.merge(
    registry,
    left_on="node_key",
    right_on="entity_key",
    how="left",
    validate="one_to_one",
)

assert nodes["entity_key"].notna().all()
nodes = nodes.drop(columns="entity_key")

# Prefer source catalogue names where available.
has_catalogue_name = (
    nodes["catalogue_name"].fillna("")
    .str.strip()
    .ne("")
)

nodes.loc[
    has_catalogue_name, "display_name"
] = nodes.loc[
    has_catalogue_name, "catalogue_name"
]

# Preserve original endpoint orientation in raw records.
raw_path = OUT / "directed_source_records.csv"
r.to_csv(raw_path, index=False)

# Canonical endpoint ordering.
# A canonical relationship is identified by its endpoints
# AND its biological evidence attributes.
first_is_lower = r["source_key"] <= r["target_key"]

r["node_a"] = r["source_key"].where(
    first_is_lower, r["target_key"]
)
r["node_b"] = r["target_key"].where(
    first_is_lower, r["source_key"]
)

edge_fields = [
    "node_a", "node_b",
    "Evidence", "Association",
    "PK", "PD", "PMIDs",
]

# Group identical evidence without inventing
# additional biological relationships.
edges = (
    r.groupby(
        edge_fields,
        dropna=False,
        sort=True
    )
    .agg(
        source_record_count=("source_row", "size"),
        first_source_row=("source_row", "min"),
    )
    .reset_index()
)

# Stable hash of endpoint keys and evidence attributes.
def make_edge_id(row):
    content = json.dumps(
        [str(row[x]) for x in edge_fields],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

edges["edge_id"] = edges.apply(
    make_edge_id, axis=1
)

assert edges["edge_id"].is_unique
assert edges["source_record_count"].sum() == len(r)

node_keys = set(nodes["node_key"])
assert set(edges["node_a"]).issubset(node_keys)
assert set(edges["node_b"]).issubset(node_keys)

# Identify PGx target relations without making
# them special message-passing edges yet.
a_type = edges["node_a"].str.split(":", n=1).str[0]
b_type = edges["node_b"].str.split(":", n=1).str[0]

edges["is_drug_gene_target_family"] = (
    ((a_type == "Chemical") & (b_type == "Gene"))
    |
    ((a_type == "Gene") & (b_type == "Chemical"))
)

# Retain semantic endpoint-type information.
edges["relation_family"] = (
    a_type + "__" + b_type
)

edges = edges[[
    "edge_id",
    "node_a", "node_b",
    "relation_family",
    "Evidence", "Association", "PK", "PD", "PMIDs",
    "source_record_count",
    "first_source_row",
    "is_drug_gene_target_family",
]]

node_path = OUT / "nodes.csv"
edge_path = OUT / "edges.csv"

nodes.to_csv(node_path, index=False)
edges.to_csv(edge_path, index=False)

print("\n=== CLINPGX CORE GRAPH ===")
print("Nodes:", len(nodes))
print("Canonical evidence edges:", len(edges))
print("Original directed source records:", len(r))

print("\nNODE TYPES")
print(nodes["node_type"].value_counts().to_string())

print("\nRELATION FAMILIES")
print(
    edges["relation_family"]
    .value_counts()
    .to_string()
)

print("\nSOURCE RECORD MULTIPLICITY")
print(
    edges["source_record_count"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nTARGET-FAMILY EDGES")
print(int(edges["is_drug_gene_target_family"].sum()))

print("\nUNMATCHED CATALOGUE ENTITIES")
print(
    nodes["catalogue_present"]
    .fillna("")
    .astype(str)
    .str.lower()
    .eq("false")
    .sum()
)

manifest = {
    "graph_version": "clinpgx_core_v1",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "source_sha256": sha256(
        RAW / "relationships.tsv"
    ),
    "node_count": len(nodes),
    "canonical_evidence_edge_count": len(edges),
    "directed_source_record_count": len(r),
    "target_family_edge_count": int(
        edges["is_drug_gene_target_family"].sum()
    ),
    "node_types": nodes["node_type"]
        .value_counts().to_dict(),
    "relation_families": edges["relation_family"]
        .value_counts().to_dict(),
    "node_sha256": sha256(node_path),
    "edge_sha256": sha256(edge_path),
    "raw_record_sha256": sha256(raw_path),
    "note": (
        "Master evidence graph only. "
        "Do not use directly as a training message graph. "
        "Split-specific target and context leakage controls "
        "must be applied before GNN training."
    )
}

(OUT / "graph_manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

print("\nSUCCESS: ClinPGx core evidence graph built.")
