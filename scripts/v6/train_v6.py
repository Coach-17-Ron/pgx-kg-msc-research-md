"""Unified trainer for Objectives 2 and 3, version 6.

One script, six architectures
-----------------------------
v5 spread this across train_rgcn_v1, train_rgat_blocks8_v1,
train_hgt_v1, train_string_gnn_v1, five molecular_matched
scripts and several ablation variants. Differences between those
files were a source of variation that had nothing to do with the
thing being measured. Here every configuration runs through
identical code and differs only in its arguments.

What changed from v5
--------------------
1.  Depth. v5 propagated once. Reaching a gene from a drug needs
    at least two hops once Chemical-to-Gene edges exist, so the
    default is two layers.

2.  Drug encoding. v5 always scored with the raw molecular
    encoding, taken before propagation, so no graph information
    could reach the drug side regardless of the graph. The
    --drug-encoding flag selects that behaviour (molecular) or
    the propagated representation (graph).

3.  Graph scope. v5 gave GCN and GraphSAGE the STRING gene-gene
    subgraph while the relational models saw all relations, so
    architecture and scope were confounded. Here every
    architecture sees the same edges; GCN and GraphSAGE simply
    ignore the relation types.

4.  Fixed-budget reporting. Both best-epoch and final-epoch
    validation metrics are recorded. Differencing two separately
    selected maxima biases ablation effects upward, so the
    final-epoch numbers give an unbiased comparison.

5.  Restarts. --restart varies initialisation on a fixed split,
    which is what makes the restart standard deviation estimable.

Metric code is imported from scripts/phase_c/ranking_v2.py
rather than reimplemented, so v6 numbers are computed by the
evaluator whose v1 equivalence is covered by tests.

Test labels are never read here.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import (
    GCNConv, HGTConv, RGATConv, RGCNConv, SAGEConv,
)

sys.path.insert(0, "scripts/phase_c")
from ranking_v2 import (  # noqa: E402
    evaluate_candidate_ranking,
    pu_pairwise_loss,
)

NODE_TYPES = (
    "Chemical", "Disease", "Gene",
    "Haplotype", "Pathway", "Variant",
)

DIM = 128
MOLECULAR_FEATURES = 2057

ARCHITECTURES = ("mlp", "gcn", "sage", "rgcn", "rgat", "hgt")
SOURCES = ("ClinPGx", "STRING", "Reactome", "SSI_DDI")


class Encoder(nn.Module):
    """Molecular features for eligible chemicals, else identity."""

    def __init__(self, counts, dim=DIM):
        super().__init__()
        self.chemical_encoder = nn.Sequential(
            nn.Linear(MOLECULAR_FEATURES, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, dim),
        )
        self.chemical_fallback = nn.Embedding(
            counts["Chemical"], dim
        )
        self.node_embeddings = nn.ModuleDict({
            node_type: nn.Embedding(counts[node_type], dim)
            for node_type in NODE_TYPES
            if node_type != "Chemical"
        })
        nn.init.normal_(self.chemical_fallback.weight, std=0.02)
        for embedding in self.node_embeddings.values():
            nn.init.normal_(embedding.weight, std=0.02)

    def forward(self, molecular_x, available):
        molecular_z = self.chemical_encoder(molecular_x)
        ids = torch.arange(
            molecular_x.shape[0], device=molecular_x.device
        )
        chemical_z = torch.where(
            available[:, None],
            molecular_z,
            self.chemical_fallback(ids),
        )
        representations = {"Chemical": chemical_z}
        for node_type, embedding in self.node_embeddings.items():
            representations[node_type] = embedding.weight
        return representations


class Ranker(nn.Module):
    def __init__(
        self, architecture, counts, metadata, n_relations,
        n_candidates, layers, drug_encoding,
    ):
        super().__init__()
        self.architecture = architecture
        self.layers = layers
        self.drug_encoding = drug_encoding
        self.encoder = Encoder(counts)
        self.gene_bias = nn.Parameter(torch.zeros(n_candidates))

        self.convolutions = nn.ModuleList()
        for _ in range(layers):
            if architecture == "rgcn":
                self.convolutions.append(
                    RGCNConv(
                        DIM, DIM,
                        num_relations=n_relations,
                        num_bases=4,
                        root_weight=True,
                    )
                )
            elif architecture == "rgat":
                self.convolutions.append(
                    RGATConv(
                        DIM, DIM,
                        num_relations=n_relations,
                        num_blocks=8,
                    )
                )
            elif architecture == "hgt":
                self.convolutions.append(
                    HGTConv(DIM, DIM, metadata, heads=2)
                )
            elif architecture == "gcn":
                self.convolutions.append(GCNConv(DIM, DIM))
            elif architecture == "sage":
                self.convolutions.append(SAGEConv(DIM, DIM))

    def propagate(self, representations, graph):
        """Return the per-type representations after passing."""
        if self.architecture == "mlp" or not self.convolutions:
            return representations

        if self.architecture == "hgt":
            current = dict(representations)
            for convolution in self.convolutions:
                updated = convolution(
                    current, graph["edge_index_dict"]
                )
                current = {
                    key: current[key]
                    + 0.5 * F.relu(updated[key])
                    if key in updated else current[key]
                    for key in current
                }
            return current

        stacked = torch.cat(
            [representations[t] for t in NODE_TYPES], dim=0
        )
        for convolution in self.convolutions:
            if self.architecture in ("gcn", "sage"):
                propagated = convolution(
                    stacked, graph["homogeneous_edge_index"]
                )
            else:
                propagated = convolution(
                    stacked,
                    graph["edge_index"],
                    graph["edge_type"],
                )
            stacked = stacked + 0.5 * F.relu(propagated)

        offsets = graph["offsets"]
        counts = graph["counts"]
        return {
            t: stacked[offsets[t]: offsets[t] + counts[t]]
            for t in NODE_TYPES
        }

    def forward(
        self, drug_ids, molecular_x, available, graph,
        candidate_ids,
    ):
        representations = self.encoder(molecular_x, available)
        updated = self.propagate(representations, graph)

        if self.drug_encoding == "graph":
            drug_z = updated["Chemical"][drug_ids]
        else:
            drug_z = representations["Chemical"][drug_ids]

        gene_z = updated["Gene"][candidate_ids]
        return drug_z @ gene_z.T + self.gene_bias


def build_graph_inputs(graph, vocabulary, drop, device):
    """Tensors for every architecture, with one source removed."""
    counts = {t: int(graph[t].num_nodes) for t in NODE_TYPES}
    offsets, cursor = {}, 0
    for node_type in NODE_TYPES:
        offsets[node_type] = cursor
        cursor += counts[node_type]

    kept = [
        relation for relation in vocabulary
        if drop is None or drop not in relation[1]
    ]
    dropped = [r for r in vocabulary if r not in kept]

    edge_index_dict, global_edges, edge_types = {}, [], []
    for relation_id, relation in enumerate(vocabulary):
        local = graph[relation].edge_index.to(device)
        if relation not in kept:
            local = local[:, :0]
        edge_index_dict[relation] = local
        if local.numel() == 0:
            continue
        source, _, target = relation
        shifted = local.clone()
        shifted[0] += offsets[source]
        shifted[1] += offsets[target]
        global_edges.append(shifted)
        edge_types.append(
            torch.full(
                (local.size(1),), relation_id,
                dtype=torch.long, device=device,
            )
        )

    if global_edges:
        edge_index = torch.cat(global_edges, dim=1)
        edge_type = torch.cat(edge_types)
    else:
        edge_index = torch.zeros(
            (2, 0), dtype=torch.long, device=device
        )
        edge_type = torch.zeros(
            (0,), dtype=torch.long, device=device
        )

    return {
        "counts": counts,
        "offsets": offsets,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "edge_index_dict": edge_index_dict,
        "homogeneous_edge_index": edge_index,
        "dropped_relations": [list(r) for r in dropped],
        "edges_used": int(edge_index.shape[1]),
    }


def eligible_unlabelled(supervision, candidates, minimum):
    """Candidate genes with no training annotation, per drug."""
    blocked = {}
    for category in (
        "train_positive", "train_explicit_negative",
        "train_ambiguous",
    ):
        pairs = supervision[category]
        for drug, gene in pairs.T.tolist():
            blocked.setdefault(drug, set()).add(gene)

    universe = set(candidates.tolist())
    eligible = {}
    for drug in sorted(
        set(supervision["train_positive"][0].tolist())
    ):
        remaining = sorted(universe - blocked.get(drug, set()))
        if len(remaining) < minimum:
            raise ValueError(
                f"Drug {drug} has only {len(remaining)} "
                "eligible comparisons"
            )
        eligible[drug] = torch.tensor(
            remaining, dtype=torch.long
        )
    return eligible


def sample_unlabelled(eligible, drugs, n, generator):
    return torch.stack([
        eligible[int(drug)][
            torch.randperm(
                len(eligible[int(drug)]), generator=generator
            )[:n]
        ]
        for drug in drugs.tolist()
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture", choices=ARCHITECTURES, required=True
    )
    parser.add_argument(
        "--condition", choices=["strict", "connected"],
        required=True,
    )
    parser.add_argument(
        "--drug-encoding", choices=["molecular", "graph"],
        default="molecular",
    )
    parser.add_argument(
        "--ablation",
        choices=["none", "no_edges", *SOURCES],
        default="none",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--restart", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="full30")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)

    run_seed = args.seed + 100003 * args.restart
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(run_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    root = Path(f"artifacts/pyg/v6_{args.condition}")
    manifest = json.loads((root / "manifest.json").read_text())
    vocabulary = [
        tuple(r) for r in manifest["relation_vocabulary"]
    ]

    seed_dir = root / f"seed_{args.seed}"
    graph = torch.load(
        seed_dir / "heterodata.pt",
        map_location="cpu",
        weights_only=False,
    )
    supervision = torch.load(
        seed_dir / "supervision.pt",
        map_location="cpu",
        weights_only=False,
    )
    if set(graph.edge_types) != set(vocabulary):
        raise ValueError(
            "Graph relations disagree with the vocabulary"
        )

    candidates = supervision["candidate_gene_local_ids"]
    candidates_device = candidates.to(device)

    drop = None if args.ablation in ("none", "no_edges") \
        else args.ablation
    graph_inputs = build_graph_inputs(
        graph, vocabulary, drop, device
    )
    if args.ablation == "no_edges" or args.architecture == "mlp":
        graph_inputs["edge_index"] = graph_inputs[
            "edge_index"
        ][:, :0]
        graph_inputs["edge_type"] = graph_inputs[
            "edge_type"
        ][:0]
        graph_inputs["homogeneous_edge_index"] = graph_inputs[
            "edge_index"
        ]
        graph_inputs["edge_index_dict"] = {
            r: v[:, :0]
            for r, v in graph_inputs["edge_index_dict"].items()
        }
        graph_inputs["edges_used"] = 0

    molecular = torch.cat(
        [
            graph["Chemical"].morgan_fp,
            graph["Chemical"].descriptors_raw,
        ],
        dim=1,
    )
    available = graph[
        "Chemical"
    ].molecular_feature_available.clone()

    # Descriptor standardisation uses training drugs only.
    train_drugs = torch.unique(
        supervision["train_positive"][0], sorted=True
    )
    descriptors = molecular[:, 2048:]
    reference = descriptors[train_drugs]
    mean = reference.mean(dim=0)
    std = reference.std(dim=0, unbiased=False)
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    molecular[:, 2048:] = (descriptors - mean) / std
    molecular[:, 2048:] = molecular[:, 2048:].clamp(-10, 10)
    molecular = molecular.to(device)
    available = available.to(device)

    validation_drugs = torch.unique(
        supervision["validation_positive"][0], sorted=True
    )
    eligible = eligible_unlabelled(
        supervision, candidates, args.negatives
    )

    model = Ranker(
        args.architecture,
        graph_inputs["counts"],
        graph.metadata(),
        len(vocabulary),
        len(candidates),
        0 if args.architecture == "mlp" else args.layers,
        args.drug_encoding,
    ).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    generator = torch.Generator().manual_seed(run_seed)

    out_dir = Path(
        args.out
        or (
            f"artifacts/v6_runs/{args.condition}"
            f"/{args.architecture}"
            f"/{args.drug_encoding}"
            f"/{args.ablation}"
            f"/seed_{args.seed}/restart_{args.restart}"
        )
    )
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}")

    print("=" * 64)
    print(f"V6 TRAIN: {args.architecture.upper()}")
    print("=" * 64)
    for label, value in (
        ("condition", args.condition),
        ("drug encoding", args.drug_encoding),
        ("ablation", args.ablation),
        ("seed", args.seed),
        ("restart", args.restart),
        ("layers", model.layers),
        ("relations", len(vocabulary)),
        ("edges used", graph_inputs["edges_used"]),
        ("dropped relations",
         len(graph_inputs["dropped_relations"])),
        ("train drugs", len(train_drugs)),
        ("validation drugs", len(validation_drugs)),
    ):
        print(f"  {label:<20} {value}")
    print()

    positives = supervision["train_positive"]
    history = []
    best = {"MRR": -1.0}
    best_epoch = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(
            positives.shape[1], generator=generator
        )
        total, batches = 0.0, 0

        for start in range(0, len(order), args.batch_size):
            index = order[start: start + args.batch_size]
            drugs = positives[0, index]
            genes = positives[1, index]
            unlabelled = sample_unlabelled(
                eligible, drugs, args.negatives, generator
            )

            scores = model(
                drugs.to(device), molecular, available,
                graph_inputs, candidates_device,
            )
            column = {
                int(g): i
                for i, g in enumerate(candidates.tolist())
            }
            positive_columns = torch.tensor(
                [column[int(g)] for g in genes.tolist()],
                device=device,
            )
            unlabelled_columns = torch.tensor(
                [
                    [column[int(g)] for g in row]
                    for row in unlabelled.tolist()
                ],
                device=device,
            )
            rows = torch.arange(len(index), device=device)

            loss = pu_pairwise_loss(
                scores[rows, positive_columns],
                scores[rows[:, None], unlabelled_columns],
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.item())
            batches += 1

        model.eval()
        with torch.no_grad():
            scores = model(
                validation_drugs.to(device), molecular,
                available, graph_inputs, candidates_device,
            ).cpu()
        metrics, _ = evaluate_candidate_ranking(
            validation_drugs, candidates, scores,
            supervision["validation_positive"],
        )
        record = {
            "epoch": epoch,
            "loss": total / max(batches, 1),
            **{
                k: v for k, v in metrics.items()
                if isinstance(v, (int, float))
            },
        }
        history.append(record)
        print(
            f"  epoch {epoch:>3}  loss {record['loss']:.4f}"
            f"  val MRR {metrics['MRR']:.4f}"
        )

        if metrics["MRR"] > best["MRR"]:
            best = dict(record)
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    out_dir.mkdir(parents=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "epoch": best_epoch,
            "seed": args.seed,
            "restart": args.restart,
            "condition": args.condition,
            "architecture": args.architecture,
            "drug_encoding": args.drug_encoding,
            "ablation": args.ablation,
            "candidate_gene_local_ids": candidates,
            "relation_vocabulary": [
                list(r) for r in vocabulary
            ],
            "validation_metrics": best,
        },
        out_dir / "best_checkpoint.pt",
    )

    results = {
        "experiment": "v6",
        "architecture": args.architecture,
        "condition": args.condition,
        "drug_encoding": args.drug_encoding,
        "ablation": args.ablation,
        "seed": args.seed,
        "restart": args.restart,
        "best_epoch": best_epoch,
        "best_validation_metrics": {
            k: v for k, v in best.items() if k != "epoch"
        },
        "final_epoch_validation_metrics": {
            k: v for k, v in history[-1].items() if k != "epoch"
        },
        "history": history,
        "test_labels_accessed": False,
        "config": {
            "epochs": args.epochs,
            "negatives": args.negatives,
            "layers": model.layers,
            "batch_size": args.batch_size,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "run_seed": run_seed,
            "relations": len(vocabulary),
            "edges_used": graph_inputs["edges_used"],
            "dropped_relations": graph_inputs[
                "dropped_relations"
            ],
        },
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print(
        f"\nbest epoch {best_epoch}  "
        f"val MRR {best['MRR']:.4f}   "
        f"final-epoch val MRR "
        f"{history[-1]['MRR']:.4f}"
    )
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
