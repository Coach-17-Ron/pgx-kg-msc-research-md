from collections import defaultdict
from pathlib import Path
import json
import torch

SEEDS = [17, 29, 43, 71, 101]
ROOT = Path("artifacts/pyg")
OUT = Path("artifacts/phase_c/heterogeneous_schema_v1.json")

assert not OUT.exists(), f"Refusing overwrite: {OUT}"

all_relations = defaultdict(dict)
node_types_reference = None
per_seed = {}

for seed in SEEDS:
    path = ROOT / (
        f"v5_conservative_seed{seed}_v2/heterodata.pt"
    )

    graph = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    node_types = tuple(sorted(graph.node_types))

    if node_types_reference is None:
        node_types_reference = node_types
    else:
        assert node_types == node_types_reference

    per_seed[str(seed)] = {
        "node_types": {
            n: int(graph[n].num_nodes)
            for n in graph.node_types
        },
        "relations": len(graph.edge_types)
    }

    for src, rel, dst in graph.edge_types:
        key = (src, rel, dst)
        ei = graph[key].edge_index

        all_relations[key][str(seed)] = int(
            ei.shape[1]
        )

print("=== NODE TYPES ===")
for node_type in node_types_reference:
    print(node_type)

print("\n=== RELATION COUNTS ===")
for seed in SEEDS:
    print(
        f"Seed {seed}: "
        f"{per_seed[str(seed)]['relations']} relations"
    )

common = [
    r for r, counts in all_relations.items()
    if len(counts) == len(SEEDS)
]

variable = [
    r for r, counts in all_relations.items()
    if len(counts) < len(SEEDS)
]

print("\nUnion of relation types:", len(all_relations))
print("Present in all seeds:", len(common))
print("Absent in at least one seed:", len(variable))

print("\n=== VARIABLE RELATIONS ===")
for src, rel, dst in sorted(variable):
    counts = all_relations[(src, rel, dst)]
    text = " | ".join(
        f"{seed}:{counts.get(str(seed), 0)}"
        for seed in SEEDS
    )
    print(f"{src} --{rel}--> {dst} | {text}")

print("\n=== NODE TYPE PAIR COVERAGE ===")
pairs = defaultdict(int)

for src, rel, dst in all_relations:
    pairs[(src, dst)] += 1

for pair, count in sorted(pairs.items()):
    print(
        f"{pair[0]} -> {pair[1]}: "
        f"{count} relation types"
    )

schema = {
    "seeds": SEEDS,
    "node_types": list(node_types_reference),
    "union_relation_count": len(all_relations),
    "common_relation_count": len(common),
    "variable_relation_count": len(variable),
    "relations": [
        {
            "source": src,
            "relation": rel,
            "target": dst,
            "edge_counts": {
                str(seed): counts.get(str(seed), 0)
                for seed in SEEDS
            }
        }
        for (src, rel, dst), counts
        in sorted(all_relations.items())
    ]
}

OUT.write_text(json.dumps(schema, indent=2) + "\n")

print("\nSaved:", OUT)
print("SUCCESS: Heterogeneous schema audited.")
