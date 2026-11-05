import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

from data_v1 import load_phase_c_seed
from ranking_v1 import (
    pu_pairwise_loss,
    sample_train_comparisons,
    evaluate_candidate_ranking,
)


class MolecularReference(nn.Module):
    def __init__(self, n_genes=1717):
        super().__init__()

        self.drug_encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

        self.gene_embeddings = nn.Embedding(
            n_genes, 128
        )
        self.gene_bias = nn.Parameter(
            torch.zeros(n_genes)
        )

        nn.init.normal_(
            self.gene_embeddings.weight,
            mean=0.0,
            std=1.0
        )

    def encode_drugs(self, x):
        return self.drug_encoder(x)

    def score_candidates(self, drug_z):
        return (
            drug_z @ self.gene_embeddings.weight.T
            + self.gene_bias
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU unavailable. Run inside a GPU allocation."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Record deterministic configuration.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda")
    data = load_phase_c_seed(args.seed)

    output = Path(
        f"artifacts/phase_c/"
        f"molecular_reference_init1_v1/seed_{args.seed}"
    )

    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output}"
        )

    output.mkdir(parents=True)

    candidate_ids = data.candidate_gene_ids
    n_genes = len(candidate_ids)

    gene_to_col = torch.full(
        (data.graph["Gene"].num_nodes,),
        -1,
        dtype=torch.long
    )
    gene_to_col[candidate_ids] = torch.arange(n_genes)

    train_pairs = data.supervision[
        "train_positive"
    ]

    train_drugs = train_pairs[0]
    train_gene_cols = gene_to_col[train_pairs[1]]

    if bool((train_gene_cols < 0).any()):
        raise ValueError("Training gene missing from candidates")

    validation_pairs = data.supervision[
        "validation_positive"
    ]

    validation_drugs = torch.unique(
        validation_pairs[0], sorted=True
    )

    model = MolecularReference(n_genes).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr
    )

    x = data.molecular_x.to(device)

    train_drugs_gpu = train_drugs.to(device)
    train_gene_cols_gpu = train_gene_cols.to(device)

    generator = torch.Generator().manual_seed(
        args.seed + 10000
    )

    best_mrr = -1.0
    best_epoch = None
    best_metrics = None
    history = []

    print("=== PHASE C MOLECULAR REFERENCE ===")
    print("Seed:", args.seed)
    print("Device:", device)
    print("Training positives:", len(train_drugs))
    print("Validation drugs:", len(validation_drugs))
    print("Candidate genes:", n_genes)
    print("Unknown comparisons per positive:", args.negatives)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        _, _, unknown_genes = sample_train_comparisons(
            data,
            train_pairs,
            n_unlabelled=args.negatives,
            generator=generator
        )

        unknown_cols = gene_to_col[unknown_genes]

        if bool((unknown_cols < 0).any()):
            raise ValueError("Unknown gene outside candidates")

        unknown_cols = unknown_cols.to(device)

        drug_z = model.encode_drugs(
            x[train_drugs_gpu]
        )

        gene_weights = model.gene_embeddings.weight

        positive_gene_z = gene_weights[
            train_gene_cols_gpu
        ]

        positive_scores = (
            (drug_z * positive_gene_z).sum(dim=-1)
            + model.gene_bias[train_gene_cols_gpu]
        )

        unknown_gene_z = gene_weights[unknown_cols]

        unknown_scores = (
            (drug_z[:, None, :] * unknown_gene_z)
            .sum(dim=-1)
            + model.gene_bias[unknown_cols]
        )

        loss = pu_pairwise_loss(
            positive_scores, unknown_scores
        )

        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}"
            )

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_z = model.encode_drugs(
                x[validation_drugs.to(device)]
            )

            scores = model.score_candidates(
                validation_z
            )

            metrics, _ = evaluate_candidate_ranking(
                validation_drugs,
                candidate_ids,
                scores,
                validation_pairs
            )

        row = {
            "epoch": epoch,
            "loss": float(loss.item()),
            **metrics
        }
        history.append(row)

        # Select ONLY by validation MRR.
        if metrics["MRR"] > best_mrr:
            best_mrr = metrics["MRR"]
            best_epoch = epoch
            best_metrics = dict(metrics)

            torch.save({
                "model_state_dict": model.state_dict(),
                "seed": args.seed,
                "epoch": epoch,
                "candidate_gene_local_ids": candidate_ids,
                "descriptor_mean": data.descriptor_mean,
                "descriptor_std": data.descriptor_std,
                "validation_metrics": best_metrics,
                "config": vars(args),
            }, output / "best_checkpoint.pt")

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:02d} "
                f"loss={loss.item():.4f} "
                f"MRR={metrics['MRR']:.4f} "
                f"Hits@10={metrics['Hits@10']:.4f} "
                f"Recall@10={metrics['Recall@10']:.4f}",
                flush=True
            )

    result = {
        "experiment": "molecular_reference_v1",
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "train_positive_pairs": int(train_pairs.shape[1]),
        "candidate_genes": n_genes,
        "training_policy": (
            "positive-versus-sampled-unlabelled "
            "pairwise softplus"
        ),
        "explicit_negatives_used_as_labels": False,
        "test_labels_accessed": False,
        "torch_version": torch.__version__,
        "config": vars(args),
        "history": history,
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

    print("\nCheckpoint:", output / "best_checkpoint.pt")
    print("Results:", output / "results.json")
    print("No test labels accessed.")
    print("SUCCESS: Phase C molecular reference completed.")


if __name__ == "__main__":
    main()
