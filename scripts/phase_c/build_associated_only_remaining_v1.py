from pathlib import Path
from collections import Counter
from copy import deepcopy
import json

import pandas as pd
import torch

BASE = Path("artifacts")
OUT = BASE / "phase_c/associated_only_view_v1"

REL = ("Disease", "ClinPGx_Disease_to_Gene", "Gene")
REV = ("Gene", "reverse_ClinPGx_Disease_to_Gene", "Disease")

def pairs(tensor):
    return list(zip(tensor[0].tolist(), tensor[1].tolist()))

for seed in [29, 43, 71, 101]:
    graph_path = (
        BASE / "phase_c/heterogeneous_view_v1"
        / f"seed_{seed}.pt"
    )
    index_path = (
        BASE / "pyg"
        / f"v5_conservative_seed{seed}_v2/node_index.csv"
    )
    evidence_path = (
        BASE / "split_graphs/v5_cold_drug_targetmasked_v1"
        / f"seed_{seed}/training_message_passing_edges.csv"
    )
    output_path = OUT / f"seed_{seed}.pt"
    report_path = OUT / f"seed_{seed}_audit.json"

    if output_path.exists() or report_path.exists():
        raise FileExistsError(
            f"Seed {seed}: refusing to overwrite existing output"
        )

    graph = torch.load(
        graph_path, map_location="cpu", weights_only=False
    )
    index = pd.read_csv(
        index_path, dtype=str, keep_default_na=False
    )
    evidence = pd.read_csv(
        evidence_path, dtype=str, keep_default_na=False
    )

    assert index.node_key.is_unique
    assert not index[
        ["node_type", "local_id"]
    ].duplicated().any()

    mapping = {
        r.node_key: (r.node_type, int(r.local_id))
        for r in index.itertuples(index=False)
    }

    for kind in graph.node_types:
        actual = sorted(
            i for t, i in mapping.values() if t == kind
        )
        assert actual == list(range(graph[kind].num_nodes))

    clin = evidence.loc[
        evidence.source_database.eq("ClinPGx")
    ].copy()

    a_type = clin.node_a.str.split(":", n=1).str[0]
    b_type = clin.node_b.str.split(":", n=1).str[0]

    dg = clin.loc[
        (a_type.eq("Disease") & b_type.eq("Gene"))
        |
        (a_type.eq("Gene") & b_type.eq("Disease"))
    ].copy()

    dg["status"] = (
        dg.Association.str.strip().str.lower()
    )

    assert len(dg) == 3956
    assert dg.status.value_counts().to_dict() == {
        "associated": 3397,
        "ambiguous": 380,
        "not associated": 179
    }

    all_pairs = []
    remove_pairs = set()

    for r in dg.itertuples(index=False):
        kind_a, id_a = mapping[r.node_a]
        kind_b, id_b = mapping[r.node_b]

        if (kind_a, kind_b) == ("Disease", "Gene"):
            pair = (id_a, id_b)
        elif (kind_a, kind_b) == ("Gene", "Disease"):
            pair = (id_b, id_a)
        else:
            raise AssertionError("Unexpected node types")

        all_pairs.append(pair)
        if r.status != "associated":
            remove_pairs.add(pair)

    assert len(set(all_pairs)) == 3956
    assert len(remove_pairs) == 559

    forward = pairs(graph[REL].edge_index)
    backward = pairs(graph[REV].edge_index)

    assert Counter(forward) == Counter(all_pairs)
    assert Counter(backward) == Counter(
        (g, d) for d, g in all_pairs
    )

    keep_forward = torch.tensor(
        [p not in remove_pairs for p in forward],
        dtype=torch.bool
    )
    keep_reverse = torch.tensor(
        [
            (d, g) not in remove_pairs
            for g, d in backward
        ],
        dtype=torch.bool
    )

    assert int((~keep_forward).sum()) == 559
    assert int((~keep_reverse).sum()) == 559

    filtered = deepcopy(graph)
    filtered[REL].edge_index = (
        graph[REL].edge_index[:, keep_forward].clone()
    )
    filtered[REV].edge_index = (
        graph[REV].edge_index[:, keep_reverse].clone()
    )

    assert filtered[REL].edge_index.size(1) == 3397
    assert filtered[REV].edge_index.size(1) == 3397

    assert Counter(pairs(filtered[REV].edge_index)) == Counter(
        (g, d)
        for d, g in pairs(filtered[REL].edge_index)
    )

    for relation in graph.edge_types:
        if relation not in (REL, REV):
            assert torch.equal(
                graph[relation].edge_index,
                filtered[relation].edge_index
            ), relation

    for kind in graph.node_types:
        assert graph[kind].num_nodes == filtered[kind].num_nodes
        assert torch.equal(graph[kind].x, filtered[kind].x)

    before = sum(
        graph[r].edge_index.size(1)
        for r in graph.edge_types
    )
    after = sum(
        filtered[r].edge_index.size(1)
        for r in filtered.edge_types
    )

    assert before - after == 1118

    # All assertions must pass before writing either file.
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(filtered, output_path)

    report = {
        "seed": seed,
        "original_directed_edges": before,
        "filtered_directed_edges": after,
        "removed_forward": 559,
        "removed_reverse": 559,
        "retained_per_direction": 3397,
        "other_relations_unchanged": True,
        "node_features_unchanged": True,
        "test_supervision_accessed": False
    }

    report_path.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(
        f"Seed {seed}: {before} -> {after} edges; "
        "1118 removed; all integrity checks PASS",
        flush=True
    )

print("\nSUCCESS: Four associated-only graph views verified.")
print("No validation or test supervision accessed.")
