import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import HGTConv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import (
    HeterogeneousNodeEncoder, NODE_TYPES
)
from ranking_v1 import (
    pu_pairwise_loss,
    sample_train_comparisons,
    evaluate_candidate_ranking
)

DIM = 128
BATCH = 256



class HGTRanker(nn.Module):
    def __init__(self, counts, metadata, n_candidates):
        super().__init__()

        self.encoder = HeterogeneousNodeEncoder(
            counts, dim=DIM
        )

        self.hgt = HGTConv(
            in_channels=DIM,
            out_channels=DIM,
            metadata=metadata,
            heads=4
        )

        self.gene_bias = nn.Parameter(
            torch.zeros(n_candidates)
        )

    def forward(
        self, drug_ids, molecular_x, available,
        edge_dict, candidate_ids
    ):
        representations = self.encoder(
            molecular_x, available
        )

        messages = self.hgt(
            representations, edge_dict
        )

        drug_z = representations["Chemical"][drug_ids]

        gene_message = messages.get("Gene")

        if gene_message is None:
            gene_z = representations["Gene"]
        else:
            gene_z = (
                representations["Gene"]
                + 0.5 * F.relu(gene_message)
            )

        gene_z = gene_z[candidate_ids]

        return drug_z @ gene_z.T + self.gene_bias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--condition",
        choices=["heterogeneous", "no_edges"],
        required=True
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--tag", default="smoke")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda")
    data = load_phase_c_seed(args.seed)

    root = Path(
        "artifacts/phase_c/heterogeneous_view_v1"
    )
    graph = torch.load(
        root / f"seed_{args.seed}.pt",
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

    counts = {
        n: graph[n].num_nodes for n in NODE_TYPES
    }

    offsets = {}
    cursor = 0
    for node_type in NODE_TYPES:
        offsets[node_type] = cursor
        cursor += counts[node_type]

    assert cursor == 12427

    edges, types = [], []
    for relation_id, relation in enumerate(relations):
        src, _, dst = relation
        ei = graph[relation].edge_index.clone()
        ei[0] += offsets[src]
        ei[1] += offsets[dst]
        edges.append(ei)
        types.append(torch.full(
            (ei.shape[1],), relation_id,
            dtype=torch.long
        ))

    edge_index = torch.cat(edges, dim=1).to(device)
    edge_type = torch.cat(types).to(device)

    if args.condition == "no_edges":
        edge_index = edge_index[:, :0]
        edge_type = edge_type[:0]

    # Convert global node indices back into the
    # heterogeneous node-local edge representation.
    edge_dict = {}

    for relation_id, relation in enumerate(relations):
        src, _, dst = relation
        ei = edge_index[
            :, edge_type == relation_id
        ].clone()

        ei[0] -= offsets[src]
        ei[1] -= offsets[dst]

        edge_dict[relation] = ei

    x = data.molecular_x.clone()
    x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
    x = x.to(device)
    available = data.molecular_mask.to(device)

    candidate_ids = data.candidate_gene_ids.to(device)

    gene_to_col = torch.full(
        (counts["Gene"],), -1, dtype=torch.long
    )
    gene_to_col[data.candidate_gene_ids] = (
        torch.arange(len(candidate_ids))
    )
    gene_to_col = gene_to_col.to(device)

    train_pairs = data.supervision["train_positive"]
    validation_pairs = data.supervision[
        "validation_positive"
    ]
    validation_drugs = torch.unique(
        validation_pairs[0], sorted=True
    )

    model = HGTRanker(
        counts, graph.metadata(), len(candidate_ids)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    generator = torch.Generator().manual_seed(
        args.seed + 10000
    )

    output = (
        Path("artifacts/phase_c/hgt_v1")
        / f"seed_{args.seed}" / args.condition / args.tag
    )
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    pair_list = list(map(tuple, train_pairs.T.tolist()))
    best_mrr = -1.0
    best_epoch = None
    best_metrics = None
    history = []

    print("=== PHASE C HGT TRAINER ===")
    print("Seed:", args.seed)
    print("Condition:", args.condition)
    print("Edges:", edge_index.shape[1])
    print("Relations:", len(relations))
    print("Training positives:", len(pair_list))
    print("Validation drugs:", len(validation_drugs))
    print("Device:", device, flush=True)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(pair_list)
        model.train()
        losses = []

        for start in range(0, len(pair_list), BATCH):
            batch = torch.tensor(
                pair_list[start:start+BATCH],
                dtype=torch.long
            ).T.contiguous()

            drugs, positives, unlabelled = (
                sample_train_comparisons(
                    data, batch,
                    n_unlabelled=args.negatives,
                    generator=generator
                )
            )

            drug_ids = drugs.to(device)
            positive_cols = gene_to_col[
                positives.to(device)
            ]
            unknown_cols = gene_to_col[
                unlabelled.to(device)
            ]

            assert bool((positive_cols >= 0).all())
            assert bool((unknown_cols >= 0).all())

            scores = model(
                drug_ids, x, available,
                edge_dict, candidate_ids
            )

            positive_scores = scores.gather(
                1, positive_cols[:, None]
            ).squeeze(1)
            unknown_scores = scores.gather(
                1, unknown_cols
            )

            loss = pu_pairwise_loss(
                positive_scores, unknown_scores
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            scores = model(
                validation_drugs.to(device),
                x, available,
                edge_dict, candidate_ids
            )
            metrics, _ = evaluate_candidate_ranking(
                validation_drugs,
                data.candidate_gene_ids,
                scores,
                validation_pairs
            )

        mean_loss = float(np.mean(losses))
        history.append({
            "epoch": epoch,
            "loss": mean_loss,
            **metrics
        })

        if metrics["MRR"] > best_mrr:
            best_mrr = metrics["MRR"]
            best_epoch = epoch
            best_metrics = dict(metrics)
            torch.save({
                "model_state_dict": model.state_dict(),
                "seed": args.seed,
                "epoch": epoch,
                "condition": args.condition,
                "relation_vocabulary": relations,
                "candidate_gene_local_ids":
                    data.candidate_gene_ids,
                "descriptor_mean": data.descriptor_mean,
                "descriptor_std": data.descriptor_std,
                "validation_metrics": best_metrics,
                "config": vars(args)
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

    result = {
        "experiment": "hgt_v1",
        "seed": args.seed,
        "condition": args.condition,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "history": history,
        "test_labels_accessed": False,
        "config": vars(args)
    }
    (output / "results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )

    print("\n=== BEST VALIDATION CHECKPOINT ===")
    print("Best epoch:", best_epoch)
    for name in (
        "MRR", "Hits@1", "Hits@5",
        "Hits@10", "Recall@10"
    ):
        print(f"{name}: {best_metrics[name]:.4f}")

    print(
        "Peak GPU memory (MB):",
        round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2
        )
    )
    print("Saved:", output)
    print("No test labels accessed.")
    print("SUCCESS: HGT training completed.")


if __name__ == "__main__":
    main()
