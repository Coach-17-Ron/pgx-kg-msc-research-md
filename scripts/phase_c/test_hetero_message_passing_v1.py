from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import (
    HeterogeneousNodeEncoder, NODE_TYPES
)

SEED = 17
DIM = 128

torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type != "cuda":
    raise RuntimeError(
        "Run this test inside a GPU allocation"
    )

data = load_phase_c_seed(SEED)

graph_path = Path(
    "artifacts/phase_c/heterogeneous_view_v1/"
    "seed_17.pt"
)

graph = torch.load(
    graph_path,
    map_location="cpu",
    weights_only=False
)

assert len(graph.edge_types) == 22

node_counts = {
    node_type: graph[node_type].num_nodes
    for node_type in NODE_TYPES
}

encoder = HeterogeneousNodeEncoder(
    node_counts, dim=DIM
).to(device)

# Each relation gets its own message transformation.
# Root transformations are disabled because we add a
# shared residual connection outside HeteroConv.
relations = {
    relation: SAGEConv(
        (DIM, DIM),
        DIM,
        aggr="mean",
        root_weight=False
    )
    for relation in graph.edge_types
}

conv = HeteroConv(
    relations, aggr="sum"
).to(device)

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
x = x.to(device)

available = data.molecular_mask.to(device)

edge_index_dict = {
    relation: graph[relation].edge_index.to(device)
    for relation in graph.edge_types
}

print("=== HETEROGENEOUS MESSAGE-PASSING TEST ===")
print("Device:", device)
print("Node types:", len(NODE_TYPES))
print("Relation types:", len(edge_index_dict))
print(
    "Directed edges:",
    sum(edges.shape[1] for edges in edge_index_dict.values())
)

encoder.train()
conv.train()

representations = encoder(x, available)
messages = conv(representations, edge_index_dict)

updated = {}

for node_type in NODE_TYPES:
    base = representations[node_type]

    if node_type in messages:
        propagated = messages[node_type]
        updated[node_type] = (
            base + 0.5 * F.relu(propagated)
        )
    else:
        updated[node_type] = base

    assert updated[node_type].shape == (
        node_counts[node_type], DIM
    )

    assert torch.isfinite(
        updated[node_type]
    ).all()

    print(
        f"{node_type}: PASS | "
        f"{tuple(updated[node_type].shape)}"
    )

# Verify that genuine edges affect gene embeddings.
encoder.eval()
conv.eval()

with torch.no_grad():
    baseline = encoder(x, available)

    real_messages = conv(
        baseline, edge_index_dict
    )

    empty_edges = {
        relation: torch.empty(
            (2, 0),
            dtype=torch.long,
            device=device
        )
        for relation in edge_index_dict
    }

    empty_messages = conv(
        baseline, empty_edges
    )

    real_gene = (
        baseline["Gene"]
        + 0.5 * F.relu(real_messages["Gene"])
    )

    empty_gene = (
        baseline["Gene"]
        + 0.5 * F.relu(empty_messages["Gene"])
    )

    graph_effect = (
        real_gene - empty_gene
    ).abs().mean().item()

    assert graph_effect > 1e-8, (
        "Gene embeddings did not respond to graph edges"
    )

    print(
        "Mean absolute gene graph effect:",
        f"{graph_effect:.8f}"
    )

encoder.train()
conv.train()

# Backpropagate a simple supervised-style score
# using actual training positive drug-gene pairs.
train_pairs = data.supervision["train_positive"]

batch_drugs = train_pairs[0, :32].to(device)
batch_genes = train_pairs[1, :32].to(device)

representations = encoder(x, available)
messages = conv(representations, edge_index_dict)

drug_z = (
    representations["Chemical"][batch_drugs]
    + 0.5 * F.relu(messages["Chemical"][batch_drugs])
)

gene_z = (
    representations["Gene"][batch_genes]
    + 0.5 * F.relu(messages["Gene"][batch_genes])
)

scores = (drug_z * gene_z).sum(dim=-1)

loss = -scores.mean()
loss.backward()

assert torch.isfinite(loss).item()

assert (
    encoder.chemical_encoder[0].weight.grad
    is not None
)

assert (
    encoder.node_embeddings["Gene"].weight.grad
    is not None
)

gene_relation_gradients = [
    p.grad
    for p in conv.parameters()
    if p.grad is not None
]

assert gene_relation_gradients, (
    "No gradients reached message-passing layers"
)

assert all(
    torch.isfinite(g).all()
    for g in gene_relation_gradients
)

print("Backward loss:", f"{loss.item():.6f}")
print("Gradient propagation: PASS")

print(
    "Peak GPU allocation (MB):",
    round(
        torch.cuda.max_memory_allocated() / 1024**2,
        2
    )
)

print(
    "SUCCESS: Heterogeneous message passing verified."
)
