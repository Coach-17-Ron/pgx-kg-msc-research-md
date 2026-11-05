import json
import sys
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import NODE_TYPES
from train_rgcn_v1 import RGCNRanker

seed = 17
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = load_phase_c_seed(seed)

root = Path("artifacts/phase_c/heterogeneous_view_v1")
graph = torch.load(
    root / f"seed_{seed}.pt",
    map_location="cpu",
    weights_only=False
)
manifest = json.loads((root / "manifest.json").read_text())
relations = [
    tuple(r) for r in manifest["relation_vocabulary"]
]

counts = {n: graph[n].num_nodes for n in NODE_TYPES}

offsets = {}
cursor = 0
for n in NODE_TYPES:
    offsets[n] = cursor
    cursor += counts[n]

edges = []
types = []

for relation_id, relation in enumerate(relations):
    src, _, dst = relation
    e = graph[relation].edge_index.clone()
    e[0] += offsets[src]
    e[1] += offsets[dst]
    edges.append(e)
    types.append(
        torch.full(
            (e.shape[1],), relation_id,
            dtype=torch.long
        )
    )

edge_index = torch.cat(edges, dim=1).to(device)
edge_type = torch.cat(types).to(device)

# Remove every Chemical -> Chemical edge.
keep = torch.ones(len(edge_type), dtype=torch.bool, device=device)

for relation_id, relation in enumerate(relations):
    if relation[0] == "Chemical" and relation[2] == "Chemical":
        keep &= edge_type != relation_id

reduced_edges = edge_index[:, keep]
reduced_types = edge_type[keep]

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
x = x.to(device)

available = data.molecular_mask.to(device)
candidates = data.candidate_gene_ids.to(device)

checkpoint_path = Path(
    "artifacts/phase_c/rgcn_v1/"
    "seed_17/heterogeneous/full30/best_checkpoint.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

model = RGCNRanker(
    counts, len(relations), len(candidates)
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

drugs = torch.unique(
    data.supervision["validation_positive"][0],
    sorted=True
).to(device)

with torch.no_grad():
    full_scores = model(
        drugs, x, available,
        edge_index, edge_type,
        candidates, offsets
    )
    reduced_scores = model(
        drugs, x, available,
        reduced_edges, reduced_types,
        candidates, offsets
    )

difference = (full_scores - reduced_scores).abs()
max_difference = difference.max().item()
mean_difference = difference.mean().item()

print("=== CHEMICAL PATH ABLATION ===")
print("Validation drugs:", len(drugs))
print("Original edges:", edge_index.shape[1])
print("Remaining edges:", reduced_edges.shape[1])
print("Removed edges:", edge_index.shape[1] - reduced_edges.shape[1])
print("Maximum absolute score change:", max_difference)
print("Mean absolute score change:", mean_difference)

assert torch.allclose(
    full_scores, reduced_scores,
    atol=1e-6, rtol=1e-6
), "Removing chemical edges changed prediction scores"

print("SUCCESS: Chemical edges do not affect current RGCN scores.")
