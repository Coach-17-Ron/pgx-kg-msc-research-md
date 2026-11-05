from pathlib import Path
import sys

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import (
    HeterogeneousNodeEncoder, NODE_TYPES
)

data = load_phase_c_seed(17)

counts = {
    n: data.graph[n].num_nodes
    for n in NODE_TYPES
}

model = HeterogeneousNodeEncoder(
    counts, dim=128
)

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)

z = model(x, data.molecular_mask)

for node_type in NODE_TYPES:
    assert z[node_type].shape == (
        counts[node_type], 128
    )
    assert torch.isfinite(z[node_type]).all()

    print(
        f"{node_type}: PASS | "
        f"{tuple(z[node_type].shape)}"
    )

assert int(data.molecular_mask.sum()) == 947
assert int((~data.molecular_mask).sum()) == 394

# Gradient flow for both molecular and fallback inputs.
loss = sum(
    value.square().mean()
    for value in z.values()
)
loss.backward()

assert model.chemical_encoder[0].weight.grad is not None
assert model.chemical_fallback.weight.grad is not None

for embedding in model.node_embeddings.values():
    assert embedding.weight.grad is not None

print("\nMolecular chemicals: 947")
print("Fallback chemicals: 394")
print("Gradient propagation: PASS")
print("SUCCESS: Heterogeneous encoder verified.")
