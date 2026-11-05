from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

BASE = Path("artifacts/graphs")
CORE = BASE / "clinpgx_string_restricted_v1"
EXT = BASE / "string_extended_onehop_v1"
OUT = BASE / "clinpgx_string_extended_v1"

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

nodes = pd.read_csv(
    CORE / "nodes.csv", dtype=str, keep_default_na=False
)
edges = pd.read_csv(
    CORE / "edges.csv", dtype=str, keep_default_na=False
)
new_nodes = pd.read_csv(
    EXT / "external_gene_nodes.csv",
    dtype=str, keep_default_na=False
)
new_edges = pd.read_csv(
    EXT / "core_external_edges.csv",
    dtype=str, keep_default_na=False
)

assert len(nodes) == 7497
assert len(edges) == 38344
assert len(new_nodes) == 2838
assert len(new_edges) == 19411

assert nodes.node_key.is_unique
assert new_nodes.node_key.is_unique
assert set(nodes.node_key).isdisjoint(set(new_nodes.node_key))
assert new_nodes.node_type.eq("Gene").all()

# Keep STRING's external gene identifiers distinct
# from PharmGKB identifiers.
assert new_nodes.node_key.str.startswith("GeneEnsembl:").all()

new_nodes["source_id"] = new_nodes["ensembl_gene_id"]
new_nodes["display_name"] = new_nodes["ensembl_gene_id"]
new_nodes["catalogue_present"] = "external"
new_nodes["catalogue_source"] = "STRING_v12.5"

# Preserve the original core columns and add external metadata.
all_nodes = pd.concat(
    [nodes, new_nodes],
    ignore_index=True,
    sort=False
).fillna("")

assert all_nodes.node_key.is_unique

# Validate source/target orientations.
core_keys = set(nodes.node_key)
external_keys = set(new_nodes.node_key)

assert set(new_edges.node_a).issubset(core_keys)
assert set(new_edges.node_b).issubset(external_keys)
assert new_edges[["node_a", "node_b"]].duplicated().sum() == 0

# Create provenance-aware identifiers for new associations.
def edge_id(a, b):
    payload = json.dumps(
        ["STRING_v12.5", "functional_association", a, b],
        separators=(",", ":")
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

additional = new_edges.copy()
additional["edge_id"] = [
    edge_id(a, b)
    for a, b in zip(additional.node_a, additional.node_b)
]
additional["source_edge_id"] = ""
additional["relation_family"] = "Gene__Gene"
additional["source_database"] = "STRING"
additional["source_relation"] = "functional_association"
additional["Evidence"] = ""
additional["Association"] = ""
additional["PK"] = ""
additional["PD"] = ""
additional["PMIDs"] = ""
additional["source_record_count"] = "1"
additional["first_source_row"] = ""
additional["is_drug_gene_target_family"] = "False"
additional["string_version"] = "12.5"
additional["string_score_threshold"] = "900"

# Preserve existing edge schema and evidence columns.
for col in edges.columns:
    if col not in additional.columns:
        additional[col] = ""

all_edges = pd.concat(
    [edges, additional.reindex(columns=edges.columns)],
    ignore_index=True,
    sort=False
).fillna("")

assert all_edges.edge_id.is_unique
assert len(all_nodes) == 10335
assert len(all_edges) == 57755

all_keys = set(all_nodes.node_key)
assert set(all_edges.node_a).issubset(all_keys)
assert set(all_edges.node_b).issubset(all_keys)

core_pairs = set(zip(edges.node_a, edges.node_b))
external_pairs = set(zip(additional.node_a, additional.node_b))
assert core_pairs.isdisjoint(external_pairs)

all_pairs = core_pairs | external_pairs
assert len(all_pairs) == 57242

# All existing evidence records must survive unchanged.
assert all_edges.iloc[:len(edges)][edges.columns].reset_index(
    drop=True
).equals(edges.reset_index(drop=True))

OUT.mkdir(parents=True)

node_path = OUT / "nodes.csv"
edge_path = OUT / "edges.csv"
all_nodes.to_csv(node_path, index=False)
all_edges.to_csv(edge_path, index=False)

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {
    "graph_version": "clinpgx_string_extended_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "nodes": len(all_nodes),
    "gene_nodes": int(all_nodes.node_type.eq("Gene").sum()),
    "source_specific_edges": len(all_edges),
    "distinct_endpoint_pairs": len(all_pairs),
    "new_external_gene_nodes": len(new_nodes),
    "new_external_edges": len(additional),
    "new_external_core_genes_connected": new_edges.node_a.nunique(),
    "string_threshold": 900,
    "external_minimum_core_neighbours": 3,
    "node_sha256": sha256(node_path),
    "edge_sha256": sha256(edge_path),
    "warning": (
        "Master evidence graph only. Split-specific leakage controls "
        "must be applied before model training."
    )
}

(OUT / "graph_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== CLINPGX + EXTENDED STRING ===")
print("Total nodes:", len(all_nodes))
print("Gene nodes:", int(all_nodes.node_type.eq("Gene").sum()))
print("Source-specific edges:", len(all_edges))
print("Distinct endpoint pairs:", len(all_pairs))
print("New external genes:", len(new_nodes))
print("New functional edges:", len(additional))
print("Core genes connected externally:", new_edges.node_a.nunique())
print("SUCCESS: V3 expanded evidence graph assembled.")
