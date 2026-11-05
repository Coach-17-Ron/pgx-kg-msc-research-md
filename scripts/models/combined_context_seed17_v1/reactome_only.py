from pathlib import Path
from collections import defaultdict
import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

USE_STRING = False
USE_PATHWAYS = True
SEED = 17
EPOCHS = 30
BATCH = 256
NEGATIVES = 16
DIM = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROOT = Path("artifacts/pyg/v5_conservative_seed17_v2")
SUP = Path("artifacts/pyg/v5_conservative_seed17_supervision_v1")
FEATURES = Path("data/processed/v5_molecular_features_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")

graph = torch.load(
    ROOT / "heterodata.pt",
    map_location="cpu",
    weights_only=False
)
labels = torch.load(
    SUP / "supervision.pt",
    map_location="cpu",
    weights_only=False
)

index = pd.read_csv(ROOT / "node_index.csv", dtype=str)
feature_index = pd.read_csv(
    FEATURES / "drug_feature_index.csv", dtype=str
)
split = pd.read_csv(
    SPLITS / "seed_17.csv", dtype=str
)

features = np.load(FEATURES / "features.npz")

fp = features["fingerprints"].astype(np.float32)
desc = features["descriptors_raw"].astype(np.float32)

chem_index = index[index.node_type == "Chemical"]
chem_map = dict(zip(
    chem_index.node_key,
    chem_index.local_id.astype(int)
))

feature_drugs = feature_index.node_key.tolist()

train_drugs = set(
    split.loc[split["split"] == "train", "node_key"]
)
val_drugs = set(
    split.loc[split["split"] == "validation", "node_key"]
)

train_rows = np.array([
    i for i, drug in enumerate(feature_drugs)
    if drug in train_drugs
])

mean = desc[train_rows].mean(axis=0)
std = desc[train_rows].std(axis=0)
std = np.where(std < 1e-8, 1.0, std)
desc = np.clip((desc - mean) / std, -10, 10)

x = np.zeros(
    (graph["Chemical"].num_nodes, 2057),
    dtype=np.float32
)

for i, key in enumerate(feature_drugs):
    x[chem_map[key], :2048] = fp[i]
    x[chem_map[key], 2048:] = desc[i]

x = torch.tensor(x, device=device)

candidate_ids = labels[
    "candidate_gene_local_ids"
].to(device)

n_genes = graph["Gene"].num_nodes

# STRING and Reactome biological contexts.
membership = graph[
    ("Gene", "Reactome_membership", "Pathway")
].edge_index.to(device)

gene_src = membership[0]
path_dst = membership[1]
n_pathways = graph["Pathway"].num_nodes

gene_degree = torch.bincount(
    gene_src, minlength=n_genes
).clamp(min=1).float().to(device)

path_degree = torch.bincount(
    path_dst, minlength=n_pathways
).clamp(min=1).float().to(device)

string_forward = graph[
    ("Gene", "STRING_functional", "Gene")
].edge_index.to(device)

string_reverse = graph[
    ("Gene", "reverse_STRING_functional", "Gene")
].edge_index.to(device)

string_edges = torch.cat(
    [string_forward, string_reverse], dim=1
)

string_src = string_edges[0]
string_dst = string_edges[1]

string_degree = torch.bincount(
    string_dst, minlength=n_genes
).clamp(min=1).float().to(device)

edge_index = membership

gene_lookup = {
    int(g): i
    for i, g in enumerate(candidate_ids.tolist())
}

def convert_pairs(name):
    pairs = labels[name]
    drugs = pairs[0].tolist()
    genes = pairs[1].tolist()
    return [
        (int(d), gene_lookup[int(g)])
        for d, g in zip(drugs, genes)
    ]

train_pos = convert_pairs("train_positive")
train_amb = convert_pairs("train_ambiguous")
train_neg = convert_pairs("train_explicit_negative")
val_pos = convert_pairs("validation_positive")

# Exclude all previously annotated training pairs from
# unlabelled comparison sampling.
blocked = defaultdict(set)

for pairs in (train_pos, train_amb, train_neg):
    for d, g in pairs:
        blocked[d].add(g)

all_candidates = np.arange(len(candidate_ids))

pools = {
    d: np.setdiff1d(
        all_candidates,
        np.array(sorted(forbidden), dtype=np.int64),
        assume_unique=True
    )
    for d, forbidden in blocked.items()
}

val_groups = defaultdict(set)
for d, g in val_pos:
    val_groups[d].add(g)

assert len(val_groups) == len(val_drugs)
assert len(train_pos) == 3483

class GraphRanker(nn.Module):
    def __init__(self):
        super().__init__()

        self.drug_encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, DIM)
        )

        self.gene_embedding = nn.Embedding(
            n_genes, DIM
        )

        nn.init.normal_(
            self.gene_embedding.weight,
            std=0.02
        )

        self.gcn = nn.Linear(
            DIM, DIM, bias=True
        )

        self.gene_bias = nn.Parameter(
            torch.zeros(len(candidate_ids))
        )

    def forward(self, drug_features):
        drug_z = self.drug_encoder(drug_features)

        original = self.gene_embedding.weight
        context = original

        if USE_STRING:
            string_sum = original.new_zeros(
                (n_genes, DIM)
            )
            string_sum.index_add_(
                0, string_dst, original[string_src]
            )
            string_context = (
                string_sum / string_degree[:, None]
            )

            # No-neighbour genes retain their own features.
            has_string = torch.bincount(
                string_dst, minlength=n_genes
            ).to(device) > 0

            string_context = torch.where(
                has_string[:, None],
                string_context,
                original
            )

            context = context + 0.5 * (
                string_context - original
            )

        if USE_PATHWAYS:
            path_sum = original.new_zeros(
                (n_pathways, DIM)
            )
            path_sum.index_add_(
                0, path_dst, original[gene_src]
            )
            path_z = path_sum / path_degree[:, None]

            gene_sum = original.new_zeros(
                (n_genes, DIM)
            )
            gene_sum.index_add_(
                0, gene_src, path_z[path_dst]
            )

            pathway_context = (
                gene_sum / gene_degree[:, None]
            )

            has_pathway = torch.bincount(
                gene_src, minlength=n_genes
            ).to(device) > 0

            pathway_context = torch.where(
                has_pathway[:, None],
                pathway_context,
                original
            )

            context = context + 0.5 * (
                pathway_context - original
            )

        propagated = self.gcn(context)
        gene_z = original + 0.5 * F.relu(propagated)
        candidate_z = gene_z[candidate_ids]

        return (
            drug_z @ candidate_z.T
            + self.gene_bias
        )

model = GraphRanker().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)

def evaluate():
    model.eval()

    rr, h1, h5, h10, recall = [], [], [], [], []

    with torch.no_grad():
        for d, positives in sorted(val_groups.items()):
            scores = model(x[d:d+1]).squeeze(0)
            order = torch.argsort(
                scores, descending=True, stable=True
            )

            rank = torch.empty_like(order)
            rank[order] = torch.arange(
                1, len(order) + 1, device=device
            )

            pr = rank[list(positives)].cpu().numpy()
            best = pr.min()

            rr.append(1.0 / best)
            h1.append(float(best <= 1))
            h5.append(float(best <= 5))
            h10.append(float(best <= 10))
            recall.append(np.mean(pr <= 10))

    return np.array([
        np.mean(rr),
        np.mean(h1),
        np.mean(h5),
        np.mean(h10),
        np.mean(recall)
    ])

best_mrr = -1
best_epoch = 0
best_state = None

print("=== COMBINED CONTEXT: REACTOME_ONLY ===")
print("Seed:", SEED)
print("Device:", device)
print("Train positives:", len(train_pos))
print("Candidate genes:", len(candidate_ids))
print("Reactome enabled:", USE_PATHWAYS)
print("STRING enabled:", USE_STRING)
print("Validation drugs:", len(val_groups))

for epoch in range(1, EPOCHS + 1):
    random.shuffle(train_pos)
    model.train()
    losses = []

    for start in range(0, len(train_pos), BATCH):
        batch = train_pos[start:start+BATCH]

        d = torch.tensor(
            [a for a, b in batch],
            dtype=torch.long,
            device=device
        )
        g = torch.tensor(
            [b for a, b in batch],
            dtype=torch.long,
            device=device
        )

        neg = np.stack([
            np.random.choice(
                pools[a], NEGATIVES, replace=False
            )
            for a, b in batch
        ])

        neg = torch.tensor(
            neg, dtype=torch.long, device=device
        )

        scores = model(x[d])
        positive = scores.gather(1, g[:, None])
        negative = scores.gather(1, neg)

        loss = F.softplus(
            negative - positive
        ).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))

    metrics = evaluate()

    if metrics[0] > best_mrr:
        best_mrr = float(metrics[0])
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"Epoch {epoch:02d} "
            f"loss={np.mean(losses):.4f} "
            f"MRR={metrics[0]:.4f} "
            f"Hits@10={metrics[3]:.4f}"
        )

model.load_state_dict(best_state)
metrics = evaluate()

print("\n=== BEST VALIDATION CHECKPOINT ===")
print("Best epoch:", best_epoch)

for name, value in zip(
    ["MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10"],
    metrics
):
    print(f"{name}: {value:.4f}")

print("\nMolecular-only MLP seed 17 reference:")
print("MRR: 0.3762")
print("Hits@10: 0.6632")
print("Recall@10: 0.4408")

print("\nNo test labels accessed.")
print("reactome prototype completed.")
