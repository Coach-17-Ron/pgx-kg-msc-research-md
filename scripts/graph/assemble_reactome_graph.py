from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

BASE = Path("artifacts/graphs")
V3 = BASE / "clinpgx_string_extended_v1"
REACTOME = BASE / "reactome_human_layer_v1"
OUT = BASE / "clinpgx_string_reactome_v1"

if OUT.exists():
    raise FileExistsError(
        f"Versioned output already exists: {OUT}"
    )

def load(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

def stable_id(source, relation, a, b, evidence=""):
    payload = json.dumps(
        [source, relation, a, b, evidence],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

nodes = load(V3 / "nodes.csv")
edges = load(V3 / "edges.csv")
pathways = load(REACTOME / "pathway_nodes.csv")
membership = load(
    REACTOME / "gene_pathway_memberships.csv"
)

assert len(nodes) == 10335
assert len(edges) == 57755
assert len(pathways) == 2092
assert len(membership) == 28733

assert nodes.node_key.is_unique
assert edges.edge_id.is_unique
assert pathways.node_key.is_unique

existing_keys = set(nodes.node_key)
new_keys = set(pathways.node_key)

assert existing_keys.isdisjoint(new_keys)
assert pathways.node_type.eq("Pathway").all()

assert membership[
    ["gene_node", "pathway_node"]
].duplicated().sum() == 0

assert set(membership.gene_node).issubset(existing_keys)
assert set(membership.pathway_node).issubset(new_keys)

gene_types = nodes.set_index("node_key")["node_type"]
assert gene_types.loc[
    membership.gene_node
].eq("Gene").all()

# Add pathway metadata without losing existing node columns.
pathway_additions = pd.DataFrame({
    "node_key": pathways["node_key"],
    "node_type": "Pathway",
    "source_id": pathways["pathway_id"],
    "display_name": pathways["pathway_name"],
    "catalogue_present": "external",
    "catalogue_source": "Reactome",
    "source_database": "Reactome",
    "reactome_species": pathways["species"],
    "reactome_pathway_id": pathways["pathway_id"],
})

all_nodes = pd.concat(
    [nodes, pathway_additions],
    ignore_index=True,
    sort=False
).fillna("")

assert all_nodes.node_key.is_unique
assert len(all_nodes) == 12427

# Create Reactome-specific evidence records.
added = pd.DataFrame({
    "node_a": membership["gene_node"],
    "node_b": membership["pathway_node"],
    "relation_family": "Gene__Pathway",
    "source_database": "Reactome",
    "source_relation": "participates_in_pathway",
    "Evidence": membership["evidence_codes"],
    "Association": "",
    "PK": "",
    "PD": "",
    "PMIDs": "",
    "source_record_count": "1",
    "first_source_row": "",
    "is_drug_gene_target_family": "False",
    "string_version": "",
    "string_score_threshold": "",
})

added["reactome_evidence_codes"] = (
    membership["evidence_codes"].to_numpy()
)
added["reactome_pathway_id"] = (
    membership["pathway_id"].to_numpy()
)

added["edge_id"] = [
    stable_id(
        "Reactome",
        "participates_in_pathway",
        a, b, evidence
    )
    for a, b, evidence in zip(
        added.node_a,
        added.node_b,
        added.reactome_evidence_codes
    )
]

added["source_edge_id"] = ""

# Preserve V3 edge fields and add Reactome metadata.
for col in ["reactome_evidence_codes", "reactome_pathway_id"]:
    if col not in edges.columns:
        edges[col] = ""

all_columns = list(edges.columns)

for col in added.columns:
    if col not in all_columns:
        all_columns.append(col)

for col in all_columns:
    if col not in added.columns:
        added[col] = ""

all_edges = pd.concat(
    [
        edges.reindex(columns=all_columns),
        added.reindex(columns=all_columns),
    ],
    ignore_index=True
).fillna("")

assert all_edges.edge_id.is_unique
assert len(all_edges) == 86488

all_keys = set(all_nodes.node_key)

assert set(all_edges.node_a).issubset(all_keys)
assert set(all_edges.node_b).issubset(all_keys)

old_pairs = set(zip(edges.node_a, edges.node_b))
new_pairs = set(zip(added.node_a, added.node_b))

assert len(new_pairs) == len(added)
assert old_pairs.isdisjoint(new_pairs)

all_pairs = old_pairs | new_pairs
assert len(all_pairs) == 85975

# Original V3 edge attributes must remain unchanged.
original_columns = list(load(V3 / "edges.csv").columns)

assert all_edges.iloc[:len(edges)][
    original_columns
].reset_index(drop=True).equals(
    load(V3 / "edges.csv").reset_index(drop=True)
)

OUT.mkdir(parents=True)

node_path = OUT / "nodes.csv"
edge_path = OUT / "edges.csv"

all_nodes.to_csv(node_path, index=False)
all_edges.to_csv(edge_path, index=False)

manifest = {
    "graph_version": "clinpgx_string_reactome_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "node_count": len(all_nodes),
    "gene_nodes": int(
        all_nodes.node_type.eq("Gene").sum()
    ),
    "pathway_nodes": int(
        all_nodes.node_type.eq("Pathway").sum()
    ),
    "source_specific_edges": len(all_edges),
    "distinct_endpoint_pairs": len(all_pairs),
    "v3_edges_retained": len(edges),
    "new_reactome_membership_edges": len(added),
    "genes_with_reactome_membership": (
        membership.gene_node.nunique()
    ),
    "hierarchy_edges_included": 0,
    "nodes_sha256": digest(node_path),
    "edges_sha256": digest(edge_path),
    "input_manifests": {
        "v3": str(V3 / "graph_manifest.json"),
        "reactome": str(REACTOME / "manifest.json")
    },
    "warning": (
        "Master evidence graph, not a training graph. "
        "Drug-disjoint splits, held-out context masking "
        "and external feature provenance checks required."
    )
}

(OUT / "graph_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8"
)

print("\n=== V4 CLINPGX + STRING + REACTOME ===")
print("Total nodes:", len(all_nodes))
print("Gene nodes:", manifest["gene_nodes"])
print("Pathway nodes:", manifest["pathway_nodes"])
print("Source-specific edges:", len(all_edges))
print("Distinct endpoint pairs:", len(all_pairs))
print("Reactome membership edges:", len(added))
print(
    "Genes with pathways:",
    manifest["genes_with_reactome_membership"]
)
print("Hierarchy edges included: 0")
print("\nSUCCESS: V4 assembled.")
