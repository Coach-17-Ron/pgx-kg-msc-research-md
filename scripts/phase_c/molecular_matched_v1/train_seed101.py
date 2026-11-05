import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_v1 import load_phase_c_seed
from ranking_v1 import evaluate_candidate_ranking

SEED = 101
EPOCHS = 30
BATCH = 256
NEGATIVES = 16
DIM = 128
LR = 1e-3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

data = load_phase_c_seed(SEED)

# Confirm that original and PyG candidate ordering agree.
index = pd.read_csv(
    "artifacts/pyg/v5_conservative_seed101_v2/node_index.csv",
    dtype=str
)
genes = index[index.node_type == "Gene"].copy()
gene_lookup = dict(zip(
    genes.node_key,
    genes.local_id.astype(int)
))

original_candidates = pd.read_csv(
    "data/splits/v5_supervision_v1/candidate_genes.csv",
    dtype=str
).gene_node.tolist()

original_candidate_ids = [
    gene_lookup[key] for key in original_candidates
]

assert original_candidate_ids == (
    data.candidate_gene_ids.tolist()
), "Original and Phase C candidate ordering differ!"

# Match original feature preprocessing, including clipping.
x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)

assert x.shape == (1341, 2057)

gene_to_col = {
    gene_id: col
    for col, gene_id in enumerate(
        data.candidate_gene_ids.tolist()
    )
}

# Convert existing PyG supervision to the original
# candidate-gene column numbering.
pairs = [
    (int(drug), gene_to_col[int(gene)])
    for drug, gene in data.supervision[
        "train_positive"
    ].T.tolist()
]

# Match the original sampler:
# block positives and ambiguous relationships only.
excluded = {}

for category in ("positive", "ambiguous", "explicit_negative"):
    for drug, gene in data.supervision[
        f"train_{category}"
    ].T.tolist():
        excluded.setdefault(int(drug), set()).add(
            gene_to_col[int(gene)]
        )

all_gene_ids = np.arange(1717)
pool = {}

for drug in {d for d, _ in pairs}:
    blocked = np.array(
        sorted(excluded.get(drug, set())),
        dtype=np.int64
    )
    available = np.setdiff1d(
        all_gene_ids,
        blocked,
        assume_unique=True
    )
    assert len(available) >= NEGATIVES
    pool[drug] = available


class MolecularRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, DIM),
        )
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
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)

validation_pairs = data.supervision[
    "validation_positive"
]
validation_drugs = torch.unique(
    validation_pairs[0], sorted=True
)

best_mrr = -1.0
best_epoch = None
best_state = None
best_metrics = None
history = []

print("=== PHASE C LEGACY-COMPATIBLE REPRODUCTION ===")
print("Seed:", SEED)
print("Device: CPU")
print("Train positives:", len(pairs))
print("Validation drugs:", len(validation_drugs))
print("Candidate genes:", len(original_candidates))
print("Batch size:", BATCH)
print("Negatives:", NEGATIVES)
print("Dropout: 0.2")
print("Weight decay: 0.0001")
print("Descriptors clipped: [-10, 10]")
print("Sampler: positives + ambiguous + explicit negatives excluded")

for epoch in range(1, EPOCHS + 1):
    random.shuffle(pairs)
    model.train()
    losses = []

    for start in range(0, len(pairs), BATCH):
        batch = pairs[start:start + BATCH]

        d = torch.tensor(
            [a for a, _ in batch],
            dtype=torch.long
        )
        g = torch.tensor(
            [b for _, b in batch],
            dtype=torch.long
        )

        neg = np.stack([
            np.random.choice(
                pool[int(drug)],
                size=NEGATIVES,
                replace=False
            )
            for drug, _ in batch
        ])

        neg = torch.tensor(neg, dtype=torch.long)

        scores = model(x[d])

        positive_scores = scores.gather(
            1, g[:, None]
        )
        negative_scores = scores.gather(1, neg)

        loss = F.softplus(
            negative_scores - positive_scores
        ).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        val_scores = model(x[validation_drugs])

        metrics, _ = evaluate_candidate_ranking(
            validation_drugs,
            data.candidate_gene_ids,
            val_scores,
            validation_pairs
        )

    mean_loss = float(np.mean(losses))
    history.append({
        "epoch": epoch,
        "loss": mean_loss,
        **metrics
    })

    if metrics["MRR"] > best_mrr:
        best_mrr = float(metrics["MRR"])
        best_epoch = epoch
        best_metrics = dict(metrics)
        best_state = copy.deepcopy(
            model.state_dict()
        )

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"Epoch {epoch:02d} "
            f"loss={mean_loss:.4f} "
            f"MRR={metrics['MRR']:.4f} "
            f"Hits@10={metrics['Hits@10']:.4f} "
            f"Recall@10={metrics['Recall@10']:.4f}",
            flush=True
        )

output = Path(
    "artifacts/phase_c/"
    "molecular_matched_v1/seed_101"
)
if output.exists():
    raise FileExistsError(
        f"Output already exists: {output}"
    )
output.mkdir(parents=True)

torch.save({
    "model_state_dict": best_state,
    "seed": SEED,
    "epoch": best_epoch,
    "candidate_gene_local_ids":
        data.candidate_gene_ids,
    "descriptor_mean": data.descriptor_mean,
    "descriptor_std": data.descriptor_std,
    "descriptor_clip": 10,
    "validation_metrics": best_metrics,
}, output / "best_checkpoint.pt")

result = {
    "experiment": "molecular_matched_v1",
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_metrics": best_metrics,
    "test_labels_accessed": False,
    "history": history
}

(output / "results.json").write_text(
    json.dumps(result, indent=2) + "\n"
)

print("\n=== BEST VALIDATION CHECKPOINT ===")
print("Best epoch:", best_epoch)

for metric in (
    "MRR", "Hits@1", "Hits@5",
    "Hits@10", "Recall@10"
):
    print(f"{metric}: {best_metrics[metric]:.4f}")

print("\nHistorical reference: see original multiseed results")
print("Saved:", output)
print("No test labels accessed.")
print("SUCCESS: Legacy-compatible reproduction completed.")
