from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HGTConv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import HeterogeneousNodeEncoder, NODE_TYPES

SEED = 17
DIM = 128
HEADS = 4

torch.manual_seed(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU allocation is required")

device = torch.device("cuda")

data = load_phase_c_seed(SEED)

graph = torch.load(
    Path("artifacts/phase_c/heterogeneous_view_v1/seed_17.pt"),
    map_location="cpu",
    weights_only=False
)

assert len(graph.edge_types) == 22

counts = {
    node_type: graph[node_type].num_nodes
    for node_type in NODE_TYPES
}

metadata = graph.metadata()

edges = {
    relation: graph[relation].edge_index.to(device)
    for relation in graph.edge_types
}

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
x = x.to(device)

available = data.molecular_mask.to(device)
candidates = data.candidate_gene_ids.to(device)

class HGTRanker(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = HeterogeneousNodeEncoder(
            counts, dim=DIM
        )

        self.hgt = HGTConv(
            in_channels=DIM,
            out_channels=DIM,
            metadata=metadata,
            heads=HEADS
        )

        self.gene_bias = nn.Parameter(
            torch.zeros(len(candidates))
        )

    def forward(self, drug_ids, edge_dict):
        representations = self.encoder(x, available)
        messages = self.hgt(representations, edge_dict)

        # The prediction head uses molecular-only drug
        # embeddings to preserve cold-drug inference.
        drug_z = representations["Chemical"][drug_ids]

        # Preserve the original gene embeddings through
        # an explicit external residual connection.
        gene_message = messages.get("Gene")
        if gene_message is None:
            gene_z = representations["Gene"]
        else:
            gene_z = (
                representations["Gene"]
                + 0.5 * F.relu(gene_message)
            )

        gene_z = gene_z[candidates]

        return drug_z @ gene_z.T + self.gene_bias


model = HGTRanker().to(device)

train_pairs = data.supervision["train_positive"][:, :32]
drugs = train_pairs[0].to(device)
genes = train_pairs[1].to(device)

gene_to_col = torch.full(
    (counts["Gene"],), -1,
    dtype=torch.long, device=device
)
gene_to_col[candidates] = torch.arange(
    len(candidates), device=device
)
positive_cols = gene_to_col[genes]

assert bool((positive_cols >= 0).all())

print("=== HGT SMOKE TEST ===", flush=True)
print("Device:", device, flush=True)
print("Node types:", len(graph.node_types), flush=True)
print("Relation types:", len(graph.edge_types), flush=True)
print(
    "Directed edges:",
    sum(e.shape[1] for e in edges.values()),
    flush=True
)
print("Attention heads:", HEADS, flush=True)
print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters()),
    flush=True
)

model.eval()

with torch.no_grad():
    scores = model(drugs, edges)

assert scores.shape == (32, len(candidates))
assert torch.isfinite(scores).all()

print("Score shape:", tuple(scores.shape), flush=True)

# Confirm connectivity influences the final scores.
empty_edges = {
    relation: e[:, :0]
    for relation, e in edges.items()
}

with torch.no_grad():
    empty_scores = model(drugs, empty_edges)

difference = (scores - empty_scores).abs().mean().item()

print(
    "Mean absolute graph effect:",
    f"{difference:.8f}",
    flush=True
)
assert difference > 1e-8

# One backward pass.
model.train()
scores = model(drugs, edges)

loss = -scores.gather(
    1, positive_cols[:, None]
).mean()

assert torch.isfinite(loss)

loss.backward()

assert model.encoder.chemical_encoder[0].weight.grad is not None
assert model.encoder.node_embeddings["Gene"].weight.grad is not None

hgt_grads = [
    p.grad for p in model.hgt.parameters()
    if p.grad is not None
]

assert hgt_grads, "No gradients reached HGT"
assert all(torch.isfinite(g).all() for g in hgt_grads)

print("Backward loss:", f"{loss.item():.6f}", flush=True)
print("Gradient propagation: PASS", flush=True)
print(
    "Peak GPU allocation (MB):",
    round(torch.cuda.max_memory_allocated() / 1024**2, 2),
    flush=True
)

print("SUCCESS: HGT smoke test completed.", flush=True)
