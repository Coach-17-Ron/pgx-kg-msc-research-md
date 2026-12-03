"""GCN and GraphSAGE on the FULL heterogeneous graph.

Why this script exists
----------------------
train_string_gnn_v1.py trained GCN and GraphSAGE on the STRING
gene-gene subgraph only: 53,740 of the 183,758 directed edges, with
gene nodes carried as free embeddings and no Chemical, Variant,
Haplotype, Disease or Pathway nodes present. RGCN, RGAT and HGT were
trained on the complete 22-relation heterogeneous view. Comparing
them therefore confounded architecture with graph scope, so the
earlier conclusion that "graph architecture mattered" could not be
drawn from those runs.

This script removes the confound. It is a copy of train_rgcn_v1.py
with exactly one thing changed: the convolution. Everything else is
held identical to the RGCN run, on purpose.

  same node set            12,427 nodes, six entity types
  same encoder             HeterogeneousNodeEncoder, dim 128
  same edge set            all 22 relations, 183,758 directed edges
  same residual update     h + 0.5 * relu(propagated)
  same scoring             pre-propagation drug vector, dot product
                           with graph-updated candidate gene, plus
                           learned per-gene bias
  same optimiser           AdamW, lr 1e-3, weight decay 1e-4
  same batching            256 positives, 16 unlabelled comparisons
  same seeding             torch, numpy and random seeded from --seed
  same checkpointing       best validation MRR over --epochs
  same evaluator           ranking_v2 in v1-compatible default mode

The only difference from RGCN is that GCNConv and SAGEConv are
relation-agnostic: they see the typed edge set collapsed to a single
edge index and so cannot learn relation-specific transformations.
That isolates relation awareness as the variable under test.

Conditions
----------
  heterogeneous   full 22-relation graph, collapsed to one edge index
  no_edges        same model, no message passing (graph contribution
                  control, matching the RGCN no_edges condition)
  string_only     STRING gene-gene edges only, so the original v1
                  behaviour is reproducible inside the new harness
                  and graph SCOPE can be measured separately from
                  architecture

Running all three conditions gives two clean, separately
interpretable results:

  graph contribution  = heterogeneous minus no_edges
  graph scope effect  = heterogeneous minus string_only

Usage
-----
    python scripts/phase_c/train_homogeneous_gnn_v2.py \
        --architecture gcn --condition heterogeneous \
        --seed 17 --epochs 30 --tag full30

Requires a GPU allocation. Writes to
artifacts/phase_c/homogeneous_gnn_v2/<arch>/seed_<seed>/<condition>/<tag>/
and refuses to overwrite an existing output directory.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, SAGEConv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import (
    HeterogeneousNodeEncoder, NODE_TYPES
)
from ranking_v2 import (
    pu_pairwise_loss,
    sample_train_comparisons,
    evaluate_candidate_ranking
)

DIM = 128
BATCH = 256


class HomogeneousGNNRanker(nn.Module):
    """GCN or GraphSAGE over the collapsed heterogeneous graph.

    Deliberately mirrors RGCNRanker in train_rgcn_v1.py so that the
    convolution is the only difference between the two models.
    """

    def __init__(self, architecture, counts, n_candidates):
        super().__init__()

        self.architecture = architecture
        self.encoder = HeterogeneousNodeEncoder(counts, DIM)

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

    def forward(
        self, drug_ids, molecular_x, available,
        edge_index, candidate_ids, offsets
    ):
        representations = self.encoder(
            molecular_x, available
        )

        all_nodes = torch.cat(
            [representations[n] for n in NODE_TYPES],
            dim=0
        )

        propagated = self.gnn(all_nodes, edge_index)

        updated = (
            all_nodes + 0.5 * F.relu(propagated)
        )

        # Strict cold-drug scoring: molecular representation is used
        # directly, without graph-updated drug IDs. Identical to the
        # RGCN, RGAT and HGT rankers.
        drug_z = representations["Chemical"][drug_ids]

        gene_z = updated[
            offsets["Gene"] + candidate_ids
        ]

        return drug_z @ gene_z.T + self.gene_bias


def build_edges(graph, relations, offsets, condition, device):
    """Return one collapsed edge index for the chosen condition."""

    if condition == "string_only":
        wanted = [
            relation for relation in relations
            if "STRING" in relation[1]
        ]
        if not wanted:
            raise RuntimeError("No STRING relations found")
    else:
        wanted = list(relations)

    edges = []
    for relation in wanted:
        src, _, dst = relation
        ei = graph[relation].edge_index.clone()
        ei[0] += offsets[src]
        ei[1] += offsets[dst]
        edges.append(ei)

    edge_index = torch.cat(edges, dim=1).to(device)

    if condition == "no_edges":
        edge_index = edge_index[:, :0]

    return edge_index, wanted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=["gcn", "sage"],
        required=True
    )
    parser.add_argument(
        "--condition",
        choices=["heterogeneous", "no_edges", "string_only"],
        required=True
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--tag", default="full30")
    parser.add_argument(
        "--restart", type=int, default=0,
        help=(
            "Initialisation restart index. Changes model init and "
            "sampler streams only; the data split is unchanged. Use "
            "several restarts per condition to separate real effects "
            "from run-to-run variation."
        )
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    if args.epochs < 1 or args.negatives < 1:
        raise ValueError("Epochs and negatives must be positive")

    # The split seed stays args.seed. The restart index perturbs only
    # initialisation and sampling, so that repeated runs share the
    # same held-out drugs.
    run_seed = args.seed + 100000 * args.restart

    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)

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

    edge_index, used_relations = build_edges(
        graph, relations, offsets, args.condition, device
    )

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

    model = HomogeneousGNNRanker(
        args.architecture, counts, len(candidate_ids)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    generator = torch.Generator().manual_seed(
        run_seed + 10000
    )

    output = (
        Path("artifacts/phase_c/homogeneous_gnn_v2")
        / args.architecture
        / f"seed_{args.seed}"
        / args.condition
        / args.tag
    )
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    pair_list = list(map(tuple, train_pairs.T.tolist()))
    best_mrr = -1.0
    best_epoch = None
    best_metrics = None
    history = []

    print("=== HOMOGENEOUS GNN TRAINER V2 ===")
    print("Architecture:", args.architecture)
    print("Seed:", args.seed)
    print("Restart:", args.restart)
    print("Condition:", args.condition)
    print("Relations in view:", len(used_relations))
    print("Edges:", edge_index.shape[1])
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
                edge_index, candidate_ids, offsets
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
                edge_index, candidate_ids, offsets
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
            **{
                k: v for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
        })

        if metrics["MRR"] > best_mrr:
            best_mrr = metrics["MRR"]
            best_epoch = epoch
            best_metrics = {
                k: v for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": args.architecture,
                "seed": args.seed,
                "restart": args.restart,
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

    # The final-epoch metrics are recorded alongside the best-epoch
    # ones so that ablation comparisons can be made at a fixed epoch
    # budget, which avoids differencing two upward-biased maxima.
    final_metrics = {
        k: v for k, v in history[-1].items()
        if k != "epoch"
    }

    result = {
        "experiment": "homogeneous_gnn_v2",
        "architecture": args.architecture,
        "seed": args.seed,
        "restart": args.restart,
        "condition": args.condition,
        "relations_in_view": len(used_relations),
        "edges_in_view": int(edge_index.shape[1]),
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "final_epoch_validation_metrics": final_metrics,
        "history": history,
        "test_labels_accessed": False,
        "torch_version": torch.__version__,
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

    print("\n=== FINAL EPOCH (fixed budget) ===")
    for name in ("MRR", "Hits@10"):
        print(f"{name}: {final_metrics[name]:.4f}")

    print(
        "Peak GPU memory (MB):",
        round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2
        )
    )
    print("Saved:", output)
    print("No test labels accessed.")
    print("SUCCESS: homogeneous GNN v2 training completed.")


if __name__ == "__main__":
    main()
