from pathlib import Path
import json
import torch
from torch_geometric.data import HeteroData

SEEDS = [17, 29, 43, 71, 101]

ROOT = Path("artifacts/pyg")
OUT = Path("artifacts/phase_c/heterogeneous_view_v1")

DDI_FORWARD = ("Chemical", "SSI_DDI", "Chemical")
DDI_REVERSE = ("Chemical", "reverse_SSI_DDI", "Chemical")

def is_ddi(relation):
    src, name, dst = relation
    return (
        src == dst == "Chemical"
        and (
            name.startswith("SSI_DDI_type_")
            or name.startswith("reverse_SSI_DDI_type_")
        )
    )

def mapped_relation(relation):
    if not is_ddi(relation):
        return relation
    if relation[1].startswith("reverse_"):
        return DDI_REVERSE
    return DDI_FORWARD

def edge_multiset(edge_index):
    # Check multiplicity, not merely unique endpoints.
    from collections import Counter
    return Counter(map(tuple, edge_index.T.tolist()))

graphs = {}
relation_union = set()

for seed in SEEDS:
    path = (
        ROOT / f"v5_conservative_seed{seed}_v2"
        / "heterodata.pt"
    )

    graph = torch.load(
        path, map_location="cpu", weights_only=False
    )
    graphs[seed] = graph

    for relation in graph.edge_types:
        relation_union.add(mapped_relation(relation))

vocabulary = sorted(relation_union)

assert len(vocabulary) == 22, (
    f"Expected 22 relations, found {len(vocabulary)}"
)

# Preserve ClinPGx Chemical-Chemical evidence separately.
assert (
    "Chemical",
    "ClinPGx_Chemical_to_Chemical",
    "Chemical"
) in vocabulary

assert (
    "Chemical",
    "reverse_ClinPGx_Chemical_to_Chemical",
    "Chemical"
) in vocabulary

assert DDI_FORWARD in vocabulary
assert DDI_REVERSE in vocabulary
assert not OUT.exists(), f"Refusing overwrite: {OUT}"

prepared = []
reports = []

for seed in SEEDS:
    original = graphs[seed]
    derived = HeteroData()

    # Retain node features and node ordering.
    for node_type in original.node_types:
        for key, value in original[node_type].items():
            derived[node_type][key] = value.clone() \
                if isinstance(value, torch.Tensor) else value

    collected = {relation: [] for relation in vocabulary}

    for relation in original.edge_types:
        target = mapped_relation(relation)
        collected[target].append(
            original[relation].edge_index
        )

    for relation in vocabulary:
        chunks = collected[relation]

        if chunks:
            edges = torch.cat(chunks, dim=1)
        else:
            edges = torch.empty(
                (2, 0), dtype=torch.long
            )

        derived[relation].edge_index = edges

    old_count = sum(
        original[r].edge_index.shape[1]
        for r in original.edge_types
    )
    new_count = sum(
        derived[r].edge_index.shape[1]
        for r in vocabulary
    )

    assert old_count == new_count, (
        seed, old_count, new_count
    )

    fwd = derived[DDI_FORWARD].edge_index
    rev = derived[DDI_REVERSE].edge_index

    assert edge_multiset(
        torch.stack([fwd[1], fwd[0]])
    ) == edge_multiset(rev), (
        f"Reverse multiplicity mismatch: seed {seed}"
    )

    fwd_unique = len(edge_multiset(fwd))
    fwd_duplicate_count = fwd.shape[1] - fwd_unique

    # Verify node counts and features did not change.
    for node_type in original.node_types:
        assert (
            derived[node_type].num_nodes
            == original[node_type].num_nodes
        )

        for key, value in original[node_type].items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(
                    derived[node_type][key], value
                )

    report = {
        "seed": seed,
        "original_relations": len(original.edge_types),
        "consolidated_relations": len(derived.edge_types),
        "original_directed_edges": old_count,
        "consolidated_directed_edges": new_count,
        "ddi_forward_edges": int(fwd.shape[1]),
        "ddi_forward_unique_pairs": fwd_unique,
        "ddi_forward_duplicate_occurrences":
            fwd_duplicate_count,
        "status": "PASS",
    }

    reports.append(report)
    prepared.append((seed, derived))

    print(
        f"Seed {seed}: PASS | "
        f"relations={len(derived.edge_types)} | "
        f"edges={new_count} | "
        f"DDI duplicate occurrences="
        f"{fwd_duplicate_count}"
    )

OUT.mkdir(parents=True)

for seed, graph in prepared:
    torch.save(
        graph,
        OUT / f"seed_{seed}.pt"
    )

metadata = {
    "version": "heterogeneous_view_v1",
    "relation_vocabulary": [
        list(relation) for relation in vocabulary
    ],
    "ddi_mapping": {
        "forward": list(DDI_FORWARD),
        "reverse": list(DDI_REVERSE),
        "preserve_edge_multiplicity": True
    },
    "seeds": reports,
    "source_graphs_modified": False,
    "test_labels_accessed": False,
}

(OUT / "manifest.json").write_text(
    json.dumps(metadata, indent=2) + "\n"
)

print("\n=== CONSOLIDATED GRAPH SUMMARY ===")
for record in reports:
    print(
        f"Seed {record['seed']}: "
        f"{record['original_relations']} -> "
        f"{record['consolidated_relations']} relations, "
        f"{record['consolidated_directed_edges']} edges"
    )

print("\nSaved:", OUT)
print("SUCCESS: All five heterogeneous views built.")
