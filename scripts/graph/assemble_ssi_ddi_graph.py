from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

BASE = Path("artifacts/graphs")
V4 = BASE / "clinpgx_string_reactome_v1"
DDI = BASE / "ssi_ddi_restricted_v1"
OUT = BASE / "clinpgx_string_reactome_ddi_v1"

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite: {OUT}"
    )

def load(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)
    return h.hexdigest()

nodes = load(V4 / "nodes.csv")
original_edges = load(V4 / "edges.csv")
ddi = load(DDI / "ssi_ddi_edges.csv")

with open(DDI / "manifest.json") as f:
    ddi_manifest = json.load(f)

with open(V4 / "graph_manifest.json") as f:
    v4_manifest = json.load(f)

# Verify immutable input artifacts.
assert sha256(V4 / "nodes.csv") == v4_manifest["nodes_sha256"]
assert sha256(V4 / "edges.csv") == v4_manifest["edges_sha256"]
assert sha256(DDI / "ssi_ddi_edges.csv") == ddi_manifest["ddi_edges_sha256"]

assert len(nodes) == 12427
assert len(original_edges) == 86488
assert len(ddi) == 36387

assert nodes["node_key"].is_unique
assert original_edges["edge_id"].is_unique
assert ddi["edge_id"].is_unique

required = {
    "edge_id",
    "source_node",
    "target_node",
    "d1",
    "d2",
    "type",
    "relation_family",
    "relation_type",
    "interaction_description",
    "source_database",
    "split",
}
assert required.issubset(ddi.columns)

node_types = nodes.set_index("node_key")["node_type"]
node_keys = set(node_types.index)

assert set(ddi["source_node"]).issubset(node_keys)
assert set(ddi["target_node"]).issubset(node_keys)

assert node_types.loc[
    ddi["source_node"]
].eq("Chemical").all()

assert node_types.loc[
    ddi["target_node"]
].eq("Chemical").all()

assert ddi["source_node"].ne(
    ddi["target_node"]
).all(), "Self-DDIs require separate review"

assert ddi["type"].ne("0").all()
assert ddi["interaction_description"].ne("").all()
assert ddi["relation_family"].eq(
    "Chemical__Chemical"
).all()

assert set(original_edges["edge_id"]).isdisjoint(
    set(ddi["edge_id"])
)

# Keep the V4 schema. Add SSI-DDI metadata as
# source-specific fields rather than replacing
# ClinPGx edge attributes.
new_edges = pd.DataFrame({
    "edge_id": ddi["edge_id"],
    "node_a": ddi["source_node"],
    "node_b": ddi["target_node"],
    "relation_family": "Chemical__Chemical",
    "source_database": "SSI-DDI",
    "source_relation": ddi["relation_type"],
    "source_record_count": "1",
    "ddi_type": ddi["type"],
    "ddi_description": ddi["interaction_description"],
    "ddi_drugbank_d1": ddi["d1"],
    "ddi_drugbank_d2": ddi["d2"],
    "ddi_original_split": ddi["split"],
    "ddi_direction_policy": "preserve_source_order",
})

columns = list(original_edges.columns)
for col in new_edges.columns:
    if col not in columns:
        columns.append(col)

combined_edges = pd.concat(
    [
        original_edges.reindex(
            columns=columns,
            fill_value=""
        ),
        new_edges.reindex(
            columns=columns,
            fill_value=""
        )
    ],
    ignore_index=True
).fillna("")

assert combined_edges["edge_id"].is_unique
assert len(combined_edges) == 122875

assert set(combined_edges["node_a"]).issubset(
    node_keys
)
assert set(combined_edges["node_b"]).issubset(
    node_keys
)

# Do not conflate ordered source relationships
# with distinct undirected endpoint pairs.
ordered_pairs = set(zip(
    combined_edges["node_a"],
    combined_edges["node_b"]
))

unordered_pairs = set(
    tuple(sorted((a, b)))
    for a, b in zip(
        combined_edges["node_a"],
        combined_edges["node_b"]
    )
)

ddi_unordered_pairs = set(
    tuple(sorted((a, b)))
    for a, b in zip(
        ddi["source_node"],
        ddi["target_node"]
    )
)

# Verify that the original V4 portion is unchanged.
original_cols = list(original_edges.columns)

assert combined_edges.iloc[
    :len(original_edges)
][original_cols].reset_index(
    drop=True
).equals(
    original_edges.reset_index(drop=True)
)

OUT.mkdir(parents=True)

nodes.to_csv(
    OUT / "nodes.csv",
    index=False
)

combined_edges.to_csv(
    OUT / "edges.csv",
    index=False
)

manifest = {
    "graph_version": "clinpgx_string_reactome_ddi_v1",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "total_nodes": len(nodes),
    "gene_nodes": int(
        nodes["node_type"].eq("Gene").sum()
    ),
    "pathway_nodes": int(
        nodes["node_type"].eq("Pathway").sum()
    ),
    "chemical_nodes": int(
        nodes["node_type"].eq("Chemical").sum()
    ),
    "source_specific_edges": len(combined_edges),
    "v4_edges_retained": len(original_edges),
    "ssi_ddi_edges_added": len(ddi),
    "ssi_ddi_distinct_unordered_drug_pairs": (
        len(ddi_unordered_pairs)
    ),
    "ssi_ddi_drugs_connected": len(
        set(ddi["source_node"])
        | set(ddi["target_node"])
    ),
    "ssi_ddi_interaction_types": (
        ddi["type"].nunique()
    ),
    "all_distinct_ordered_endpoint_pairs": (
        len(ordered_pairs)
    ),
    "all_distinct_unordered_endpoint_pairs": (
        len(unordered_pairs)
    ),
    "ddi_source_repository_commit": (
        ddi_manifest["source_repository_commit"]
    ),
    "nodes_sha256": sha256(
        OUT / "nodes.csv"
    ),
    "edges_sha256": sha256(
        OUT / "edges.csv"
    ),
    "input_manifests": {
        "v4": str(
            V4 / "graph_manifest.json"
        ),
        "ssi_ddi": str(
            DDI / "manifest.json"
        ),
    },
    "warning": (
        "Master evidence graph only. "
        "DDI orientation is preserved from source, "
        "not independently biologically validated. "
        "Not leakage-safe for model training."
    ),
}

(OUT / "graph_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== V5 DRUG-ENRICHED GRAPH ===")
print("Total nodes:", len(nodes))
print("Source-specific edges:", len(combined_edges))
print("DDI edges added:", len(ddi))
print(
    "Distinct DDI drug pairs:",
    len(ddi_unordered_pairs)
)
print(
    "Drugs with DDI connectivity:",
    manifest["ssi_ddi_drugs_connected"]
)
print(
    "DDI interaction types:",
    manifest["ssi_ddi_interaction_types"]
)
print(
    "Distinct unordered graph pairs:",
    len(unordered_pairs)
)
print("Output:", OUT)
print("\nSUCCESS: V5 assembled.")
