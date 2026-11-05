from pathlib import Path
from collections import defaultdict
import copy
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

SEED = 17
EPOCHS = 30
BATCH = 256
NEGATIVES = 16
DIM = 128
LR = 1e-3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

base = Path("data/splits/v5_supervision_v1")
folder = base / f"seed_{SEED}"
feature_root = Path("data/processed/v5_molecular_features_v1")

def csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

split = csv(Path(
    f"data/splits/v5_cold_drug_v1/seed_{SEED}.csv"
))

index = csv(feature_root / "drug_feature_index.csv")
features = np.load(feature_root / "features.npz")

fp = features["fingerprints"].astype(np.float32)
desc = features["descriptors_raw"].astype(np.float32)

assert len(index) == len(fp) == len(desc) == 947

drugs = index.node_key.tolist()
drug_to_idx = {key: i for i, key in enumerate(drugs)}

genes = csv(base / "candidate_genes.csv").gene_node.tolist()
gene_to_idx = {key: i for i, key in enumerate(genes)}
assert len(genes) == 1717

train_drugs = set(
    split.loc[split["split"] == "train", "node_key"]
)
val_drugs = set(
    split.loc[split["split"] == "validation", "node_key"]
)

train_idx = np.array(
    [drug_to_idx[d] for d in sorted(train_drugs)]
)

# Fit scaling strictly on training drugs.
assert np.isfinite(desc).all(), "Non-finite descriptors"

mean = desc[train_idx].mean(axis=0)
std = desc[train_idx].std(axis=0)
std = np.where(std < 1e-8, 1.0, std)

desc = np.clip((desc - mean) / std, -10, 10)

x = torch.tensor(
    np.concatenate([fp, desc], axis=1),
    dtype=torch.float32
)

assert x.shape == (947, 2057)

train_pos = csv(folder / "train_positive.csv")
train_amb = csv(folder / "train_ambiguous.csv")
val_pos = csv(folder / "validation_positive.csv")

# Exclude known positives and ambiguous pairs
# from unlabelled comparison sampling.
excluded = defaultdict(set)

for frame in (train_pos, train_amb):
    for row in frame.itertuples(index=False):
        d = drug_to_idx[row.drug_node]
        g = gene_to_idx[row.gene_node]
        excluded[d].add(g)

pairs = [
    (drug_to_idx[r.drug_node],
     gene_to_idx[r.gene_node])
    for r in train_pos.itertuples(index=False)
]

assert len(pairs) == 3483

pool = {}
all_gene_ids = np.arange(len(genes))

for d in {d for d, _ in pairs}:
    blocked = np.array(sorted(excluded[d]), dtype=np.int64)
    available = np.setdiff1d(
        all_gene_ids, blocked, assume_unique=True
    )
    assert len(available) >= NEGATIVES
    pool[d] = available

val_groups = defaultdict(set)

for r in val_pos.itertuples(index=False):
    val_groups[r.drug_node].add(r.gene_node)

assert set(val_groups) == val_drugs

class MolecularRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, DIM),
        )
        # Learned gene-specific output representations.
        # These are not graph-derived gene features.
        self.gene_embeddings = nn.Embedding(1717, DIM)
        self.gene_bias = nn.Parameter(torch.zeros(1717))
        nn.init.normal_(
            self.gene_embeddings.weight,
            std=0.02
        )

    def forward(self, drug_x):
        z = self.encoder(drug_x)
        return (
            z @ self.gene_embeddings.weight.T
            + self.gene_bias
        )

model = MolecularRanker()
opt = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=1e-4
)

def evaluate():
    model.eval()
    rr, h1, h5, h10, rec10 = [], [], [], [], []

    with torch.no_grad():
        for drug in sorted(val_drugs):
            d = drug_to_idx[drug]
            scores = model(x[d:d+1]).squeeze(0)
            order = torch.argsort(
                scores, descending=True
            ).tolist()

            ranks = {
                genes[g]: rank + 1
                for rank, g in enumerate(order)
            }

            positive_ranks = [
                ranks[g] for g in val_groups[drug]
            ]
            best = min(positive_ranks)

            rr.append(1 / best)
            h1.append(float(best <= 1))
            h5.append(float(best <= 5))
            h10.append(float(best <= 10))
            rec10.append(
                sum(r <= 10 for r in positive_ranks)
                / len(positive_ranks)
            )

    return np.array([
        np.mean(rr), np.mean(h1), np.mean(h5),
        np.mean(h10), np.mean(rec10)
    ])

best_mrr = -1
best_epoch = None
best_state = None

print("=== MOLECULAR RANKER: SEED 17 ===")
print("Train positives:", len(pairs))
print("Validation drugs:", len(val_drugs))
print("Candidate genes:", len(genes))
print("Training objective: positive vs sampled unlabelled")
print("Device: CPU")

for epoch in range(1, EPOCHS + 1):
    random.shuffle(pairs)
    model.train()
    losses = []

    for start in range(0, len(pairs), BATCH):
        batch = pairs[start:start+BATCH]

        d = torch.tensor(
            [a for a, b in batch], dtype=torch.long
        )
        g = torch.tensor(
            [b for a, b in batch], dtype=torch.long
        )

        neg = np.stack([
            np.random.choice(
                pool[a], size=NEGATIVES, replace=False
            )
            for a, b in batch
        ])

        neg = torch.tensor(neg, dtype=torch.long)

        scores = model(x[d])

        positive_scores = scores.gather(
            1, g[:, None]
        )
        negative_scores = scores.gather(1, neg)

        # Pairwise ranking surrogate.
        loss = F.softplus(
            negative_scores - positive_scores
        ).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())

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
    ["MRR", "Hits@1", "Hits@5",
     "Hits@10", "Recall@10"],
    metrics
):
    print(f"{name}: {value:.4f}")

print("\nGene-popularity reference (seed 17):")
print("MRR: 0.2972")
print("Hits@10: 0.5474")
print("Recall@10: 0.3675")

print("\nNo test labels were accessed.")
print("Prototype completed.")
