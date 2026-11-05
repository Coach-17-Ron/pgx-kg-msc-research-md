from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

SEED = 101
MASTER = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
CONTEXT = Path("artifacts/split_graphs/v5_cold_drug_conservative_v1")
FEATURES = Path("data/processed/v5_molecular_features_v1")
OUT = Path("artifacts/pyg/v5_conservative_seed101_v2")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

def load(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

nodes = load(MASTER / "nodes.csv")
edges = load(
    CONTEXT / f"seed_{SEED}" / "training_message_passing_edges.csv"
)
index = load(FEATURES / "drug_feature_index.csv")

features = np.load(FEATURES / "features.npz")

fp = features["fingerprints"]
desc = features["descriptors_raw"]

assert len(index) == len(fp) == len(desc) == 947
assert fp.shape[1] == 2048
assert desc.shape[1] == 9

data = HeteroData()
global_to_local = {}

# Stable per-type indexing.
for kind, group in nodes.groupby("node_type", sort=True):
    group = group.sort_values("node_key").reset_index(drop=True)
    keys = group["node_key"].tolist()

    data[kind].num_nodes = len(keys)
    data[kind].x = torch.ones(
        (len(keys), 1), dtype=torch.float32
    )

    for local_id, key in enumerate(keys):
        assert key not in global_to_local
        global_to_local[key] = (kind, local_id)

# Molecular features are stored separately.
# Missing entries are zero-padded for tensor storage,
# but distinguished by an explicit availability mask.
chemical = nodes[
    nodes["node_type"].eq("Chemical")
].sort_values("node_key").reset_index(drop=True)

chem_lookup = {
    key: i for i, key in enumerate(chemical["node_key"])
}

chemical_fp = torch.zeros(
    (len(chemical), 2048), dtype=torch.float32
)
chemical_desc = torch.zeros(
    (len(chemical), 9), dtype=torch.float32
)
available = torch.zeros(
    len(chemical), dtype=torch.bool
)

for i, key in enumerate(index["node_key"]):
    j = chem_lookup[key]

    chemical_fp[j] = torch.from_numpy(
        fp[i].astype(np.float32)
    )
    chemical_desc[j] = torch.from_numpy(
        desc[i].astype(np.float32)
    )
    available[j] = True

assert available.sum().item() == 947

data["Chemical"].morgan_fp = chemical_fp
data["Chemical"].descriptors_raw = chemical_desc
data["Chemical"].molecular_feature_available = available

# Preserve source-specific edge distinctions.
# Reverse relations are structural message-passing
# channels, not newly asserted biological facts.
relations = {}

for row in edges.itertuples(index=False):
    a_kind, a_idx = global_to_local[row.node_a]
    b_kind, b_idx = global_to_local[row.node_b]

    if row.source_database == "SSI-DDI":
        relation = f"SSI_DDI_type_{row.ddi_type}"
    elif row.source_database == "STRING":
        relation = "STRING_functional"
    elif row.source_database == "Reactome":
        relation = "Reactome_membership"
    else:
        relation = "ClinPGx_" + row.relation_family.replace("__", "_to_")

    forward = (a_kind, relation, b_kind)
    reverse = (b_kind, "reverse_" + relation, a_kind)

    relations.setdefault(forward, []).append((a_idx, b_idx))
    relations.setdefault(reverse, []).append((b_idx, a_idx))

for edge_type, pairs in relations.items():
    edge_index = torch.tensor(
        pairs, dtype=torch.long
    ).t().contiguous()

    data[edge_type].edge_index = edge_index

    src_type, _, dst_type = edge_type

    assert edge_index[0].max().item() < data[src_type].num_nodes
    assert edge_index[1].max().item() < data[dst_type].num_nodes

assert sum(
    int(data[t].edge_index.shape[1])
    for t in data.edge_types
) == 2 * len(edges)

OUT.mkdir(parents=True)

torch.save(
    data,
    OUT / "heterodata.pt"
)

pd.DataFrame(
    [
        {
            "node_key": key,
            "node_type": kind,
            "local_id": local_id
        }
        for key, (kind, local_id) in global_to_local.items()
    ]
).to_csv(OUT / "node_index.csv", index=False)

manifest = {
    "seed": SEED,
    "context": "conservative",
    "nodes": len(nodes),
    "source_evidence_edges": len(edges),
    "message_passing_edges": 2 * len(edges),
    "node_types": {
        k: int(data[k].num_nodes)
        for k in data.node_types
    },
    "typed_message_passing_relations": len(data.edge_types),
    "chemicals_with_molecular_features": int(available.sum()),
    "descriptors_standardised": False,
    "warning": (
        "Structural conversion only, not training-ready. "
        "Recoveries remain provisional. Node feature encoders, "
        "training-only normalisation and leakage checks pending."
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== SEED 17 HETEROGENEOUS PYG GRAPH ===")
print("Nodes:", len(nodes))
print("Source evidence edges:", len(edges))
print("Message-passing directed edges:", 2 * len(edges))
print("Node types:", data.node_types)
print("Typed relations:", len(data.edge_types))
print("Chemicals with fingerprints:", int(available.sum()))
print("Saved:", OUT)
print("\nSUCCESS: Structural PyG conversion completed.")
