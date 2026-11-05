import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v1 import load_phase_c_seed
from ranking_v1 import (
    pu_pairwise_loss,
    sample_train_comparisons,
    evaluate_candidate_ranking,
)

DIM = 128
BATCH = 256


class StringGNNRanker(nn.Module):
    def __init__(self, architecture, n_genes, n_candidates):
        super().__init__()

        self.architecture = architecture

        self.drug_encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, DIM),
        )

        self.gene_embeddings = nn.Embedding(n_genes, DIM)

        nn.init.normal_(
            self.gene_embeddings.weight,
            std=0.02
        )

        if architecture == "gcn":
            self.gnn = GCNConv(
                DIM, DIM, add_self_loops=True
            )
        elif architecture == "sage":
            self.gnn = SAGEConv(
                DIM, DIM, aggr="mean"
            )
        else:
            raise ValueError(architecture)

        self.gene_bias = nn.Parameter(
            torch.zeros(n_candidates)
        )

    def encode_genes(self, edge_index):
        original = self.gene_embeddings.weight

        propagated = self.gnn(
            original, edge_index
        )

        return original + 0.5 * F.relu(propagated)

    def forward(self, drug_features, edge_index,
                candidate_gene_ids):
        drug_z = self.drug_encoder(drug_features)
        gene_z = self.encode_genes(edge_index)
        candidate_z = gene_z[candidate_gene_ids]

        return drug_z @ candidate_z.T + self.gene_bias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=["gcn", "sage"],
        required=True
    )
    parser.add_argument(
        "--condition",
        choices=["string", "no_neighbour"],
        required=True
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument(
        "--output-tag", default="main"
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    if args.epochs < 1 or args.negatives < 1:
        raise ValueError("Epochs and negatives must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda")
    data = load_phase_c_seed(args.seed)

    output = (
        Path("artifacts/phase_c/string_gnn_v1")
        / f"seed_{args.seed}"
        / args.architecture
        / args.condition
        / args.output_tag
    )

    if output.exists():
        raise FileExistsError(output)

    graph = data.graph

    forward = graph[
        ("Gene", "STRING_functional", "Gene")
    ].edge_index

    reverse = graph[
        ("Gene", "reverse_STRING_functional", "Gene")
    ].edge_index

    string_edges = torch.cat(
        [forward, reverse], dim=1
    )

    if args.condition == "no_neighbour":
        edge_index = torch.empty(
            (2, 0), dtype=torch.long, device=device
        )
    else:
        edge_index = string_edges.to(device)

    candidate_ids = data.candidate_gene_ids.to(device)

    gene_to_column = torch.full(
        (graph["Gene"].num_nodes,),
        -1,
        dtype=torch.long
    )

    gene_to_column[
        data.candidate_gene_ids
    ] = torch.arange(len(data.candidate_gene_ids))

    gene_to_column = gene_to_column.to(device)

    x = data.molecular_x.clone()
    x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
    x = x.to(device)

    train_pairs = data.supervision["train_positive"]

    validation_pairs = data.supervision[
        "validation_positive"
    ]

    validation_drugs = torch.unique(
        validation_pairs[0], sorted=True
    )

    model = StringGNNRanker(
        architecture=args.architecture,
        n_genes=graph["Gene"].num_nodes,
        n_candidates=len(candidate_ids)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    generator = torch.Generator().manual_seed(
        args.seed + 10000
    )

    best_mrr = -1.0
    best_epoch = None
    best_metrics = None
    history = []

    output.mkdir(parents=True)

    print("=== PHASE C STRING GNN ===", flush=True)
    print("Architecture:", args.architecture)
    print("Condition:", args.condition)
    print("Seed:", args.seed)
    print("Train positives:", train_pairs.shape[1])
    print("Validation drugs:", len(validation_drugs))
    print("Candidate genes:", len(candidate_ids))
    print("Edges used:", edge_index.shape[1])
    print("Device:", device, flush=True)

    pair_list = list(map(tuple, train_pairs.T.tolist()))

    for epoch in range(1, args.epochs + 1):
        random.shuffle(pair_list)
        model.train()
        losses = []

        for start in range(0, len(pair_list), BATCH):
            batch = pair_list[start:start + BATCH]

            batch_pairs = torch.tensor(
                batch, dtype=torch.long
            ).T.contiguous()

            drugs, positive_genes, unlabelled_genes = (
                sample_train_comparisons(
                    data,
                    batch_pairs,
                    n_unlabelled=args.negatives,
                    generator=generator
                )
            )

            drugs = drugs.to(device)

            positive_cols = gene_to_column[
                positive_genes.to(device)
            ]

            unlabelled_cols = gene_to_column[
                unlabelled_genes.to(device)
            ]

            if (positive_cols < 0).any().item() or (
                unlabelled_cols < 0
            ).any().item():
                raise RuntimeError(
                    "Supervision gene outside candidate universe"
                )

            # Same 1717-gene ranking universe as the MLP.
            scores = model(
                x[drugs], edge_index, candidate_ids
            )

            positive_scores = scores.gather(
                1, positive_cols[:, None]
            ).squeeze(1)

            unknown_scores = scores.gather(
                1, unlabelled_cols
            )

            loss = pu_pairwise_loss(
                positive_scores, unknown_scores
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}"
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_scores = model(
                x[validation_drugs.to(device)],
                edge_index,
                candidate_ids
            )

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

            torch.save({
                "model_state_dict": model.state_dict(),
                "seed": args.seed,
                "epoch": epoch,
                "architecture": args.architecture,
                "condition": args.condition,
                "candidate_gene_local_ids":
                    data.candidate_gene_ids,
                "descriptor_mean": data.descriptor_mean,
                "descriptor_std": data.descriptor_std,
                "descriptor_clip": 10,
                "config": vars(args),
                "validation_metrics": best_metrics,
            }, output / "best_checkpoint.pt")

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d} "
                f"loss={mean_loss:.4f} "
                f"MRR={metrics['MRR']:.4f} "
                f"Hits@10={metrics['Hits@10']:.4f} "
                f"Recall@10={metrics['Recall@10']:.4f}",
                flush=True
            )

    results = {
        "experiment": "string_gnn_v1",
        "architecture": args.architecture,
        "condition": args.condition,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "history": history,
        "training_policy": (
            "Pairwise positive-unlabelled ranking; "
            "known training positives, ambiguous and "
            "explicit negatives excluded from sampling"
        ),
        "test_labels_accessed": False,
        "torch_version": torch.__version__,
        "config": vars(args),
    }

    (output / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print("\n=== BEST VALIDATION CHECKPOINT ===")
    print("Best epoch:", best_epoch)

    for metric in (
        "MRR", "Hits@1", "Hits@5",
        "Hits@10", "Recall@10"
    ):
        print(f"{metric}: {best_metrics[metric]:.4f}")

    print("Saved:", output)
    print("No test labels accessed.")
    print("SUCCESS: GNN experiment completed.")


if __name__ == "__main__":
    main()
