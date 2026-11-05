from pathlib import Path
from collections import Counter
from copy import deepcopy
import json

import pandas as pd
import torch

SEED = 17

BASE = Path("artifacts")
SOURCE = BASE / "phase_c/heterogeneous_view_v1/seed_17.pt"
INDEX = BASE / "pyg/v5_conservative_seed17_v2/node_index.csv"
EVIDENCE = (
    BASE / "split_graphs/v5_cold_drug_targetmasked_v1/"
    "seed_17/training_message_passing_edges.csv"
)
OUTPUT = BASE / "phase_c/associated_only_view_v1"
TARGET = OUTPUT / "seed_17.pt"
REPORT = OUTPUT / "seed_17_audit.json"

if TARGET.exists() or REPORT.exists():
    raise FileExistsError(
        "Output already exists; refusing to overwrite"
    )

graph = torch.load(
    SOURCE, map_location="cpu", weights_only=False
)
index = pd.read_csv(INDEX, dtype=str, keep_default_na=False)
evidence = pd.read_csv(EVIDENCE, dtype=str, keep_default_na=False)

assert not index.node_key.duplicated().any()
assert not index[["node_type", "local_id"]].duplicated().any()

mapping = {
    row.node_key: (row.node_type, int(row.local_id))
    for row in index.itertuples(index=False)
}

for kind in graph.node_types:
    local_ids = sorted(
        local_id
        for node_type, local_id in mapping.values()
        if node_type == kind
    )
    assert local_ids == list(range(graph[kind].num_nodes)), kind

relation = (
    "Disease", "ClinPGx_Disease_to_Gene", "Gene"
)
reverse = (
    "Gene", "reverse_ClinPGx_Disease_to_Gene", "Disease"
)

assert relation in graph.edge_types
assert reverse in graph.edge_types

clin = evidence[
    evidence.source_database.eq("ClinPGx")
].copy()

types_a = clin.node_a.str.split(":", n=1).str[0]
types_b = clin.node_b.str.split(":", n=1).str[0]

dg = clin[
    (types_a.eq("Disease") & types_b.eq("Gene"))
    |
    (types_a.eq("Gene") & types_b.eq("Disease"))
].copy()

dg["status"] = dg.Association.str.strip().str.lower()

assert set(dg.status) == {
    "associated", "ambiguous", "not associated"
}
assert len(dg) == 3956
assert int(dg.status.eq("associated").sum()) == 3397
assert int(dg.status.ne("associated").sum()) == 559

all_pairs = []
remove_pairs = []

for row in dg.itertuples(index=False):
    kind_a, id_a = mapping[row.node_a]
    kind_b, id_b = mapping[row.node_b]

    if kind_a == "Disease" and kind_b == "Gene":
        pair = (id_a, id_b)
    elif kind_a == "Gene" and kind_b == "Disease":
        pair = (id_b, id_a)
    else:
        raise AssertionError("Incorrect node mapping")

    all_pairs.append(pair)

    if row.status != "associated":
        remove_pairs.append(pair)

assert len(set(all_pairs)) == 3956
assert len(set(remove_pairs)) == 559

def pairs_from_tensor(t):
    return list(zip(t[0].tolist(), t[1].tolist()))

forward_before = pairs_from_tensor(graph[relation].edge_index)
reverse_before = pairs_from_tensor(graph[reverse].edge_index)

# Verify that the CSV and PyG graph contain
# exactly the same Disease-Gene relationships.
assert Counter(forward_before) == Counter(all_pairs), (
    "Forward PyG/CSV mapping mismatch"
)

assert Counter(reverse_before) == Counter(
    (gene, disease) for disease, gene in all_pairs
), "Reverse PyG/CSV mapping mismatch"

remove_set = set(remove_pairs)

forward_mask = torch.tensor([
    pair not in remove_set
    for pair in forward_before
], dtype=torch.bool)

reverse_mask = torch.tensor([
    (disease, gene) not in remove_set
    for gene, disease in reverse_before
], dtype=torch.bool)

assert int((~forward_mask).sum()) == 559
assert int((~reverse_mask).sum()) == 559

filtered = deepcopy(graph)

filtered[relation].edge_index = (
    graph[relation].edge_index[:, forward_mask].clone()
)
filtered[reverse].edge_index = (
    graph[reverse].edge_index[:, reverse_mask].clone()
)

# Make sure only the two intended edge stores changed.
for edge_type in graph.edge_types:
    old = graph[edge_type].edge_index
    new = filtered[edge_type].edge_index

    if edge_type not in (relation, reverse):
        assert torch.equal(old, new), edge_type

remaining_forward = pairs_from_tensor(
    filtered[relation].edge_index
)
remaining_reverse = pairs_from_tensor(
    filtered[reverse].edge_index
)

assert len(remaining_forward) == 3397
assert len(remaining_reverse) == 3397
assert not remove_set.intersection(remaining_forward)
assert Counter(remaining_reverse) == Counter(
    (gene, disease)
    for disease, gene in remaining_forward
)

for kind in graph.node_types:
    assert graph[kind].num_nodes == filtered[kind].num_nodes
    assert torch.equal(graph[kind].x, filtered[kind].x)

old_total = sum(
    graph[r].edge_index.size(1) for r in graph.edge_types
)
new_total = sum(
    filtered[r].edge_index.size(1)
    for r in filtered.edge_types
)

assert old_total == 183758
assert new_total == 182640
assert old_total - new_total == 1118

OUTPUT.mkdir(parents=True, exist_ok=True)
torch.save(filtered, TARGET)

report = {
    "seed": SEED,
    "filter": "ClinPGx Disease-Gene associated-only",
    "source_graph": str(SOURCE),
    "source_node_index": str(INDEX),
    "source_evidence": str(EVIDENCE),
    "original_directed_edges": old_total,
    "filtered_directed_edges": new_total,
    "removed_forward": 559,
    "removed_reverse": 559,
    "retained_forward": 3397,
    "retained_reverse": 3397,
    "other_relations_unchanged": True,
    "test_supervision_accessed": False
}

REPORT.write_text(json.dumps(report, indent=2) + "\n")

print("=== ASSOCIATION-AWARE GRAPH AUDIT ===")
print("Seed:", SEED)
print("Original directed edges:", old_total)
print("Filtered directed edges:", new_total)
print("Removed forward edges:", 559)
print("Removed reverse edges:", 559)
print("Retained Disease-Gene edges per direction:", 3397)
print("All other relations unchanged: PASS")
print("Node representations unchanged: PASS")
print("Original V5 graph preserved: PASS")
print("No test supervision accessed.")
print("Saved:", TARGET)
print("SUCCESS: Associated-only graph verified.")
