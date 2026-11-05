import json
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import (
    HeterogeneousNodeEncoder, NODE_TYPES
)

SEED = 17
DIM = 128
BASES = 4

torch.manual_seed(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA allocation required")

device = torch.device("cuda")

data = load_phase_c_seed(SEED)

root = Path("artifacts/phase_c/heterogeneous_view_v1")

graph = torch.load(
    root / "seed_17.pt",
    map_location="cpu",
    weights_only=False
)

manifest = json.loads(
    (root / "manifest.json").read_text()
)

relations = [
    tuple(r)
    for r in manifest["relation_vocabulary"]
]

assert len(relations) == 22
assert set(relations) == set(graph.edge_types)

node_counts = {
    n: graph[n].num_nodes
    for n in NODE_TYPES
}

offsets = {}
cursor = 0

for node_type in NODE_TYPES:
    offsets[node_type] = cursor
    cursor += node_counts[node_type]

assert cursor == 12427

edges = []
edge_types = []

for relation_id, relation in enumerate(relations):
    source, _, target = relation

    ei = graph[relation].edge_index.clone()

    ei[0] += offsets[source]
    ei[1] += offsets[target]

    edges.append(ei)
    edge_types.append(
        torch.full(
            (ei.shape[1],),
            relation_id,
            dtype=torch.long
        )
    )

edge_index = torch.cat(edges, dim=1).to(device)
edge_type = torch.cat(edge_types).to(device)

assert edge_index.shape == (2, 183758)
assert edge_type.shape == (183758,)

# Molecular inputs are standardised on training drugs.
x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)

x = x.to(device)
available = data.molecular_mask.to(device)


class RGCNRanker(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = HeterogeneousNodeEncoder(
            node_counts, dim=DIM
        )

        self.rgcn = RGCNConv(
            DIM,
            DIM,
            num_relations=len(relations),
            num_bases=BASES,
            root_weight=True
        )

        self.gene_bias = nn.Parameter(
            torch.zeros(len(data.candidate_gene_ids))
        )

    def forward(self, drug_ids, ei, et):
        representations = self.encoder(x, available)

        # Concatenate node types using fixed offsets.
        all_nodes = torch.cat(
            [representations[n] for n in NODE_TYPES],
            dim=0
        )

        propagated = self.rgcn(
            all_nodes, ei, et
        )

        updated = (
            all_nodes + 0.5 * F.relu(propagated)
        )

        # IMPORTANT: held-out drugs are scored using
        # molecular features directly, without graph
        # propagation into their chemical embeddings.
        drug_z = representations["Chemical"][drug_ids]

        gene_start = offsets["Gene"]
        gene_ids = data.candidate_gene_ids.to(device)

        gene_z = updated[
            gene_start + gene_ids
        ]

        return drug_z @ gene_z.T + self.gene_bias


model = RGCNRanker().to(device)

positive_pairs = data.supervision[
    "train_positive"
][:, :32]

drugs = positive_pairs[0].to(device)
genes = positive_pairs[1].to(device)

gene_to_col = torch.full(
    (node_counts["Gene"],),
    -1,
    dtype=torch.long,
    device=device
)

gene_to_col[
    data.candidate_gene_ids.to(device)
] = torch.arange(
    len(data.candidate_gene_ids),
    device=device
)

positive_cols = gene_to_col[genes]

model.eval()

with torch.no_grad():
    real_scores = model(
        drugs, edge_index, edge_type
    )

    empty_ei = edge_index[:, :0]
    empty_et = edge_type[:0]

    empty_scores = model(
        drugs, empty_ei, empty_et
    )

    effect = (
        real_scores - empty_scores
    ).abs().mean().item()

    assert effect > 1e-8

print("=== RGCN SMOKE TEST ===")
print("Device:", device)
print("Node count:", cursor)
print("Relations:", len(relations))
print("Edges:", edge_index.shape[1])
print("Basis matrices:", BASES)
print("Score shape:", tuple(real_scores.shape))
print("Mean absolute graph effect:", f"{effect:.8f}")

model.train()

scores = model(
    drugs, edge_index, edge_type
)

loss = -scores.gather(
    1, positive_cols[:, None]
).mean()

loss.backward()

assert torch.isfinite(loss).item()

assert (
    model.encoder.chemical_encoder[0].weight.grad
    is not None
)

assert (
    model.encoder.node_embeddings["Gene"].weight.grad
    is not None
)

rgcn_grads = [
    p.grad for p in model.rgcn.parameters()
    if p.grad is not None
]

assert rgcn_grads
assert all(torch.isfinite(g).all() for g in rgcn_grads)

print("Backward loss:", f"{loss.item():.6f}")
print("Gradient propagation: PASS")
print(
    "Peak GPU allocation (MB):",
    round(
        torch.cuda.max_memory_allocated() / 1024**2,
        2
    )
)

print("SUCCESS: RGCN smoke test completed.")
