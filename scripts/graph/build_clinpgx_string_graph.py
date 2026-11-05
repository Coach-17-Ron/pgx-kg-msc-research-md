from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

CORE = Path("artifacts/graphs/clinpgx_core_v1")
STRING = Path("artifacts/graphs/string_restricted_v1")
OUT = Path("artifacts/graphs/clinpgx_string_restricted_v1")

if OUT.exists():
    raise FileExistsError(
        f"{OUT} already exists. Refusing to overwrite a "
        "versioned graph. Investigate or create a new version."
    )

nodes = pd.read_csv(
    CORE / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

core = pd.read_csv(
    CORE / "edges.csv",
    dtype=str,
    keep_default_na=False
)

string = pd.read_csv(
    STRING / "string_gene_edges.csv",
    dtype=str,
    keep_default_na=False
)

assert len(nodes) == 7497
assert len(core) == 30885
assert len(string) == 7459

assert nodes["node_key"].is_unique
assert core["edge_id"].is_unique

node_keys = set(nodes["node_key"])

assert set(core["node_a"]).issubset(node_keys)
assert set(core["node_b"]).issubset(node_keys)
assert set(string["node_a"]).issubset(node_keys)
assert set(string["node_b"]).issubset(node_keys)

assert string["node_a"].str.startswith("Gene:").all()
assert string["node_b"].str.startswith("Gene:").all()
assert (string["node_a"] < string["node_b"]).all()

score_columns = [
    "combined_score",
    "experimental",
    "database",
    "coexpression",
    "textmining",
    "neighborhood",
    "fusion",
    "cooccurence",
]

for col in score_columns:
    string[col] = pd.to_numeric(string[col], errors="raise")
    assert string[col].between(0, 1000).all()

assert string["combined_score"].ge(900).all()

# Preserve core evidence attributes exactly.
core = core.copy()
core["source_database"] = "ClinPGx"
core["source_relation"] = core["relation_family"]
core["string_version"] = ""
core["string_score_threshold"] = ""

for col in score_columns:
    core[col] = pd.NA

# Preserve STRING as a separately typed evidence layer.
string_edges = pd.DataFrame({
    "node_a": string["node_a"],
    "node_b": string["node_b"],
    "relation_family": "Gene__Gene",
    "Evidence": "",
    "Association": "",
    "PK": "",
    "PD": "",
    "PMIDs": "",
    "source_record_count": 1,
    "first_source_row": "",
    "is_drug_gene_target_family": False,
    "source_database": "STRING",
    "source_relation": "functional_association",
    "string_version": "12.5",
    "string_score_threshold": 900,
})

for col in score_columns:
    string_edges[col] = string[col].to_numpy()

def edge_hash(source, relation, a, b):
    payload = json.dumps(
        [source, relation, a, b],
        separators=(",", ":")
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

# Keep original ClinPGx evidence edge IDs in a separate field.
core["source_edge_id"] = core["edge_id"]

# New IDs are source-specific; the original IDs remain traceable.
core["edge_id"] = [
    edge_hash("ClinPGx", old_id, a, b)
    for old_id, a, b in zip(
        core["source_edge_id"],
        core["node_a"],
        core["node_b"]
    )
]

string_edges["source_edge_id"] = ""
string_edges["edge_id"] = [
    edge_hash("STRING_v12.5", "functional_association", a, b)
    for a, b in zip(
        string_edges["node_a"],
        string_edges["node_b"]
    )
]

columns = [
    "edge_id", "source_edge_id",
    "node_a", "node_b", "relation_family",
    "source_database", "source_relation",
    "Evidence", "Association", "PK", "PD", "PMIDs",
    "source_record_count", "first_source_row",
    "is_drug_gene_target_family",
    "string_version", "string_score_threshold",
] + score_columns

edges = pd.concat(
    [core[columns], string_edges[columns]],
    ignore_index=True
)

assert edges["edge_id"].is_unique
assert len(edges) == 30885 + 7459

core_pairs = set(zip(core["node_a"], core["node_b"]))
string_pairs = set(zip(
    string_edges["node_a"],
    string_edges["node_b"]
))

assert len(string_pairs) == len(string_edges)

overlap = core_pairs & string_pairs
distinct_pairs = core_pairs | string_pairs

assert len(overlap) == 513
assert len(distinct_pairs) == 37831

assert (
    edges.loc[
        edges["source_database"].eq("STRING"),
        "is_drug_gene_target_family"
    ].eq(False)
).all()

OUT.mkdir(parents=True)

nodes_path = OUT / "nodes.csv"
edges_path = OUT / "edges.csv"

nodes.to_csv(nodes_path, index=False)
edges.to_csv(edges_path, index=False)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {
    "graph_version": "clinpgx_string_restricted_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "node_count": len(nodes),
    "core_edge_count": len(core),
    "string_edge_count": len(string_edges),
    "source_specific_edge_count": len(edges),
    "distinct_endpoint_pair_count": len(distinct_pairs),
    "shared_core_string_pairs": len(overlap),
    "new_string_gene_pairs": len(string_pairs - core_pairs),
    "string_min_combined_score": 900,
    "string_mapping_policy": "strict_one_to_one",
    "nodes_sha256": sha256(nodes_path),
    "edges_sha256": sha256(edges_path),
    "source_files": {
        "core_edges_sha256": sha256(CORE / "edges.csv"),
        "string_edges_sha256": sha256(
            STRING / "string_gene_edges.csv"
        ),
    },
    "warning": (
        "Master evidence graph, not a leakage-safe training graph. "
        "Drug-disjoint masking, label removal and feature-provenance "
        "audits are required before model training."
    )
}

(OUT / "graph_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8"
)

print("\n=== EXPANDED PGX KNOWLEDGE GRAPH ===")
print("Nodes:", len(nodes))
print("ClinPGx evidence edges:", len(core))
print("STRING evidence edges:", len(string_edges))
print("Source-specific edges:", len(edges))
print("Distinct endpoint pairs:", len(distinct_pairs))
print("Overlapping ClinPGx/STRING pairs:", len(overlap))
print("New STRING gene pairs:", len(string_pairs - core_pairs))
print("\nGraph saved to:", OUT)
print("\nSUCCESS: Expanded graph construction passed.")
