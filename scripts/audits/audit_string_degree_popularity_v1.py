from pathlib import Path
import numpy as np
import pandas as pd
import torch

SEEDS = [17, 29, 43, 71, 101]
ROOT = Path("artifacts/pyg")
records = []

def spearman(x, y):
    a = pd.Series(x).rank(method="average").to_numpy()
    b = pd.Series(y).rank(method="average").to_numpy()

    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])

for seed in SEEDS:
    graph = torch.load(
        ROOT / f"v5_conservative_seed{seed}_v2/heterodata.pt",
        map_location="cpu",
        weights_only=False
    )

    sup = torch.load(
        ROOT / f"v5_conservative_seed{seed}_supervision_v1/supervision.pt",
        map_location="cpu",
        weights_only=False
    )

    n_genes = graph["Gene"].num_nodes

    # Use source-direction STRING edges only, avoiding
    # double-counting the reverse message-passing channel.
    ei = graph[
        ("Gene", "STRING_functional", "Gene")
    ].edge_index

    # Incident-edge degree: incoming plus outgoing.
    degree = torch.bincount(
        ei.flatten(), minlength=n_genes
    ).numpy()

    train_genes = sup["train_positive"][1].numpy()
    val_genes = sup["validation_positive"][1].numpy()
    candidates = sup["candidate_gene_local_ids"].numpy()

    popularity = np.bincount(
        train_genes, minlength=n_genes
    )

    candidate_degree = degree[candidates]
    candidate_frequency = popularity[candidates]

    rho = spearman(
        candidate_degree,
        candidate_frequency
    )

    val_seen = popularity[val_genes] > 0

    records.append({
        "seed": seed,
        "spearman_degree_popularity": rho,
        "candidate_mean_degree": candidate_degree.mean(),
        "validation_positive_mean_degree": degree[val_genes].mean(),
        "train_seen_positive_mean_degree":
            degree[val_genes[val_seen]].mean()
            if val_seen.any() else np.nan,
        "train_unseen_positive_mean_degree":
            degree[val_genes[~val_seen]].mean()
            if (~val_seen).any() else np.nan,
        "candidate_zero_degree_fraction":
            np.mean(candidate_degree == 0)
    })

df = pd.DataFrame(records)

print("\n=== STRING DEGREE VS GENE POPULARITY ===")
print(df.to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))

print("\n=== MEAN SPEARMAN CORRELATION ===")
print(
    f"{df.spearman_degree_popularity.mean():.4f}"
)

print("\nSUCCESS: Degree-popularity audit completed.")
