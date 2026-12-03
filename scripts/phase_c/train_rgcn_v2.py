"""RGCN trainer, version 2: restarts, fixed epoch budget, ablations.

Why this script exists
----------------------
Three separate v1 scripts (train_rgcn_v1.py, its no_edges condition,
train_rgcn_source_ablation_v1.py and train_rgcn_associated_only_v1.py)
each ran ONE run per condition per seed, and each selected its
checkpoint by the maximum validation MRR over 30 epochs. Ablation
effects were then reported as the difference between two such
maxima.

That has two problems. The maximum of a noisy sequence is biased
upward, and the bias does not cancel in a difference between runs
with different noise. And with one run per condition there is no
estimate of run-to-run variation to compare the effect against.

In the committed v1 results, seven functionally equivalent
graph-free configurations differ from one another by a mean of
0.032 validation MRR within the same seed, which is larger than
every reported ablation effect (RGCN graph contribution +0.0112,
Reactome removal -0.0066, associated-only +0.0030, STRING removal
-0.0015, SSI-DDI removal -0.0004). Those effects therefore cannot
currently be distinguished from noise.

This script fixes that by supporting:

  --restart N        repeated initialisations per condition, so the
                     noise distribution can be estimated directly
  fixed-budget       final-epoch metrics recorded next to best-epoch
                     metrics, so ablation deltas can be computed
                     without differencing two selected maxima
  one code path      every condition (full graph, no edges, source
                     removal) trained by identical code, removing
                     script-to-script implementation differences as
                     a source of variation

Conditions
----------
  --condition heterogeneous   full 22-relation graph
  --condition no_edges        no message passing
  --drop-source NAME          remove one source family before
                              training: ClinPGx, STRING, Reactome or
                              SSI_DDI. Matches the v1 matching rule,
                              which drops every relation whose name
                              contains NAME, forward and reverse.

Recommended protocol
--------------------
5 seeds x 5 restarts x {full, no_edges, 4 source removals} = 150
runs. If that is too much GPU time, 5 seeds x 3 restarts for
{full, no_edges, Reactome} = 45 runs is enough to put an interval
on the two effects the dissertation actually leans on.

Usage
-----
    python scripts/phase_c/train_rgcn_v2.py \
        --condition heterogeneous --seed 17 --restart 0 \
        --epochs 30 --tag full30

    python scripts/phase_c/train_rgcn_v2.py \
        --condition heterogeneous --drop-source Reactome \
        --seed 17 --restart 2 --epochs 30 --tag full30

Requires a GPU allocation. Refuses to overwrite existing output.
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
from torch_geometric.nn import RGCNConv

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

SOURCES = ("ClinPGx", "STRING", "Reactome", "SSI_DDI")


class RGCNRanker(nn.Module):
    """Unchanged from train_rgcn_v1.py, so results stay comparable."""

    def __init__(self, counts, n_relations, n_candidates):
        super().__init__()
        self.encoder = HeterogeneousNodeEncoder(counts, DIM)
        self.rgcn = RGCNConv(
            DIM, DIM,
            num_relations=n_relations,
            num_bases=4,
            root_weight=True
        )
        self.gene_bias = nn.Parameter(
            torch.zeros(n_candidates)
        )

    def forward(
        self, drug_ids, molecular_x, available,
        edge_index, edge_type, candidate_ids, offsets
    ):
        representations = self.encoder(
            molecular_x, available
        )

        all_nodes = torch.cat(
            [representations[n] for n in NODE_TYPES],
            dim=0
        )

        propagated = self.rgcn(
            all_nodes, edge_index, edge_type
        )

        updated = (
            all_nodes + 0.5 * F.relu(propagated)
        )

        # Strict cold-drug scoring: the drug vector is the
        # pre-propagation molecular encoding. The graph refines only
        # candidate gene representations, by one hop.
        drug_z = representations["Chemical"][drug_ids]

        gene_z = updated[
            offsets["Gene"] + candidate_ids
        ]

        return drug_z @ gene_z.T + self.gene_bias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--condition",
        choices=["heterogeneous", "no_edges"],
        required=True
    )
    parser.add_argument(
        "--drop-source",
        choices=list(SOURCES),
        default=None,
        help=(
            "Remove one source relation family before training. "
            "Only meaningful with --condition heterogeneous."
        )
    )
    parser.add_argument(
        "--restart", type=int, default=0,
        help=(
            "Initialisation restart index. Perturbs model init and "
            "sampler streams only; the data split is unchanged."
        )
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--tag", default="full30")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    if args.drop_source and args.condition == "no_edges":
        raise ValueError(
            "Source removal is meaningless without message passing"
        )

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

    edges_before = int(edge_index.shape[1])
    dropped_relations = []

    # The relation vocabulary keeps its full width even when a source
    # is removed, so num_relations stays 22 and the model's parameter
    # count is identical across ablations. Only edges are removed.
    if args.drop_source:
        dropped_relations = [
            relation for relation in relations
            if args.drop_source in relation[1]
        ]
        if not dropped_relations:
            raise RuntimeError(
                f"No relations found for {args.drop_source}"
            )

        keep = torch.ones(
            edge_index.shape[1],
            dtype=torch.bool,
            device=device
        )
        for relation in dropped_relations:
            relation_id = relations.index(relation)
            keep &= edge_type != relation_id

        edge_index = edge_index[:, keep]
        edge_type = edge_type[keep]

    if args.condition == "no_edges":
        edge_index = edge_index[:, :0]
        edge_type = edge_type[:0]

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

    model = RGCNRanker(
        counts, len(relations), len(candidate_ids)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    generator = torch.Generator().manual_seed(
        run_seed + 10000
    )

    condition_dir = args.condition
    if args.drop_source:
        condition_dir = f"without_{args.drop_source}"

    output = (
        Path("artifacts/phase_c/rgcn_v2")
        / f"seed_{args.seed}"
        / condition_dir
        / f"restart_{args.restart}"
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

    print("=== RGCN TRAINER V2 ===")
    print("Seed:", args.seed)
    print("Restart:", args.restart)
    print("Condition:", condition_dir)
    print("Relations in vocabulary:", len(relations))
    print("Relations dropped:", len(dropped_relations))
    print("Edges before removal:", edges_before)
    print("Edges in view:", edge_index.shape[1])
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
                edge_index, edge_type,
                candidate_ids, offsets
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
                edge_index, edge_type,
                candidate_ids, offsets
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
                "seed": args.seed,
                "restart": args.restart,
                "epoch": epoch,
                "condition": condition_dir,
                "dropped_source": args.drop_source,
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

    final_metrics = {
        k: v for k, v in history[-1].items()
        if k != "epoch"
    }

    result = {
        "experiment": "rgcn_v2",
        "seed": args.seed,
        "restart": args.restart,
        "condition": condition_dir,
        "dropped_source": args.drop_source,
        "dropped_relations": [
            list(r) for r in dropped_relations
        ],
        "edges_before_removal": edges_before,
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

    print("Saved:", output)
    print("No test labels accessed.")
    print("SUCCESS: RGCN v2 training completed.")


if __name__ == "__main__":
    main()
