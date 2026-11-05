import json
import sys
from pathlib import Path

import torch

ROOT = Path("artifacts/phase_c")
sys.path.insert(0, "scripts/phase_c")

from data_v1 import load_phase_c_seed
from train_rgcn_v1 import RGCNRanker, NODE_TYPES
from ranking_v1 import evaluate_candidate_ranking

SEED = 17
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

data = load_phase_c_seed(SEED)

graph = torch.load(
    ROOT / "heterogeneous_view_v1/seed_17.pt",
    map_location="cpu",
    weights_only=False
)

manifest = json.loads(
    (ROOT / "heterogeneous_view_v1/manifest.json").read_text()
)
relations = [
    tuple(x) for x in manifest["relation_vocabulary"]
]

checkpoint = torch.load(
    ROOT / "rgcn_v1/seed_17/heterogeneous/full30/"
    "best_checkpoint.pt",
    map_location="cpu",
    weights_only=False
)

assert checkpoint["seed"] == SEED
assert [tuple(r) for r in checkpoint["relation_vocabulary"]] == relations

counts = {
    name: graph[name].num_nodes
    for name in NODE_TYPES
}

offsets = {}
cursor = 0
for name in NODE_TYPES:
    offsets[name] = cursor
    cursor += counts[name]

edges, edge_types = [], []

for relation_id, relation in enumerate(relations):
    src, _, dst = relation
    ei = graph[relation].edge_index.clone()
    ei[0] += offsets[src]
    ei[1] += offsets[dst]
    edges.append(ei)
    edge_types.append(torch.full(
        (ei.size(1),),
        relation_id,
        dtype=torch.long
    ))

edge_index = torch.cat(edges, dim=1).to(device)
edge_type = torch.cat(edge_types).to(device)

model = RGCNRanker(
    counts, len(relations),
    len(data.candidate_gene_ids)
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)

available = data.molecular_mask.to(device)
candidate_ids = data.candidate_gene_ids.to(device)

validation_pairs = data.supervision["validation_positive"]
validation_drugs = torch.unique(
    validation_pairs[0], sorted=True
)

conditions = {
    "original": x.clone(),
    "no_fingerprints": x.clone(),
    "no_descriptors": x.clone()
}

conditions["no_fingerprints"][:, :2048] = 0
conditions["no_descriptors"][:, 2048:] = 0

results = {}

print("=== RGCN MOLECULAR FEATURE RELIANCE ===")

with torch.no_grad():
    for name, inputs in conditions.items():
        scores = model(
            validation_drugs.to(device),
            inputs.to(device),
            available,
            edge_index,
            edge_type,
            candidate_ids,
            offsets
        )

        metrics, _ = evaluate_candidate_ranking(
            validation_drugs,
            data.candidate_gene_ids,
            scores,
            validation_pairs
        )

        results[name] = {
            key: float(value)
            for key, value in metrics.items()
        }

        print(
            f"{name:18} "
            f"MRR={metrics['MRR']:.4f} "
            f"Hits@10={metrics['Hits@10']:.4f} "
            f"Recall@10={metrics['Recall@10']:.4f}"
        )

baseline = results["original"]["MRR"]

print("\nMRR differences from original:")
for name in ["no_fingerprints", "no_descriptors"]:
    delta = results[name]["MRR"] - baseline
    print(f"{name}: {delta:+.4f}")

out = ROOT / "molecular_reliance_seed17_v1.json"

if out.exists():
    raise FileExistsError(out)

out.write_text(json.dumps({
    "seed": SEED,
    "model": "RGCN full graph",
    "analysis": "post-training input-group perturbation",
    "metrics": results,
    "test_labels_accessed": False
}, indent=2) + "\n")

print("\nSaved:", out)
print("Test labels not accessed.")
print("SUCCESS: Molecular reliance audit completed.")
