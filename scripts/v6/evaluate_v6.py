"""Held-out test evaluation, version 6.

This is the only script in the v6 chain that reads test labels.
Training and validation never touch them, which is what makes
the test_labels_accessed flag meaningful everywhere else.

Reports per-drug best rank (what v5 reported) and per-pair
metrics side by side, plus a structural stratification: held-out
drugs split by whether they carry any drug-drug edge, since for
those without one the connected condition is mathematically
identical to strict.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, "scripts/phase_c")
sys.path.insert(0, "scripts/v6")

from ranking_v2 import evaluate_candidate_ranking  # noqa: E402
from train_v6 import Ranker, build_graph_inputs  # noqa: E402

SUPERVISION = Path("data/splits/v5_supervision_v1")
MANIFEST = Path("reports/v6/run_manifest.csv")

PER_DRUG = ("MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10")
PER_PAIR = (
    "pair_MRR_micro", "pair_Hits@1_micro",
    "pair_Hits@5_micro", "pair_Hits@10_micro",
    "pair_MRR_macro", "pair_Hits@1_macro",
    "pair_Hits@5_macro", "pair_Hits@10_macro",
)


def load_condition(condition):
    root = Path(f"artifacts/pyg/v6_{condition}")
    manifest = json.loads((root / "manifest.json").read_text())
    vocabulary = [tuple(r) for r in manifest["relation_vocabulary"]]
    return root, vocabulary


def drugs_with_context(graph):
    present = set()
    for relation in graph.edge_types:
        source, _, target = relation
        if source != "Chemical" or target != "Chemical":
            continue
        edge_index = graph[relation].edge_index
        if edge_index.numel() == 0:
            continue
        present.update(edge_index[0].tolist())
        present.update(edge_index[1].tolist())
    return present


def test_pairs(seed, node_index):
    frame = pd.read_csv(
        SUPERVISION / f"seed_{seed}" / "test_positive.csv",
        dtype=str,
    )
    drugs = {
        row.node_key: int(row.local_id)
        for row in node_index.itertuples(index=False)
        if row.node_type == "Chemical"
    }
    genes = {
        row.node_key: int(row.local_id)
        for row in node_index.itertuples(index=False)
        if row.node_type == "Gene"
    }
    return torch.tensor(
        [
            [drugs[k] for k in frame["drug_node"]],
            [genes[k] for k in frame["gene_node"]],
        ],
        dtype=torch.long,
    )


def popularity_ranks(seed, candidates, node_index):
    genes = {
        row.node_key: int(row.local_id)
        for row in node_index.itertuples(index=False)
        if row.node_type == "Gene"
    }
    train = pd.read_csv(
        SUPERVISION / f"seed_{seed}" / "train_positive.csv",
        dtype=str,
    )
    counts = Counter(genes[g] for g in train["gene_node"])
    order = sorted(
        candidates.tolist(),
        key=lambda g: (-counts.get(g, 0), g),
    )
    position = {g: i for i, g in enumerate(order)}
    scores = torch.zeros(len(candidates))
    for i, gene in enumerate(candidates.tolist()):
        scores[i] = -float(position[gene])
    return scores


def summarise(metrics):
    return {
        key: metrics[key]
        for key in (*PER_DRUG, *PER_PAIR)
        if key in metrics
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", default="O2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="reports/v6/evaluation")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)

    manifest = pd.read_csv(MANIFEST)
    if args.objective != "all":
        manifest = manifest[manifest["objective"] == args.objective]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = {}
    rows, per_drug_rows = [], []
    skipped = 0

    for run in manifest.itertuples(index=False):
        checkpoint_path = Path(run.output) / "best_checkpoint.pt"
        if not checkpoint_path.is_file():
            skipped += 1
            continue

        key = (run.condition, run.seed)
        if key not in cache:
            root, vocabulary = load_condition(run.condition)
            seed_dir = root / f"seed_{run.seed}"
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
            node_index = pd.read_csv(
                seed_dir / "node_index.csv",
                dtype={
                    "node_key": str,
                    "node_type": str,
                    "local_id": int,
                },
            )
            candidates = supervision["candidate_gene_local_ids"]
            positives = test_pairs(run.seed, node_index)
            # Context comes from the connected graph for both
            # conditions, so the same drug subsets are compared.
            context = drugs_with_context(torch.load(
                Path("artifacts/pyg/v6_connected")
                / f"seed_{run.seed}" / "heterodata.pt",
                map_location="cpu",
                weights_only=False,
            ))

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
            train_drugs = torch.unique(
                supervision["train_positive"][0], sorted=True
            )
            descriptors = molecular[:, 2048:]
            reference = descriptors[train_drugs]
            mean = reference.mean(dim=0)
            std = reference.std(dim=0, unbiased=False)
            std = torch.where(std > 1e-8, std, torch.ones_like(std))
            molecular[:, 2048:] = (
                (descriptors - mean) / std
            ).clamp(-10, 10)

            cache[key] = {
                "graph": graph,
                "vocabulary": vocabulary,
                "candidates": candidates,
                "positives": positives,
                "context": context,
                "molecular": molecular.to(device),
                "available": available.to(device),
                "test_drugs": torch.unique(positives[0], sorted=True),
            }

        state = cache[key]
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if not torch.equal(
            checkpoint["candidate_gene_local_ids"],
            state["candidates"],
        ):
            raise ValueError(
                f"{run.output}: candidate ordering mismatch"
            )

        graph_inputs = build_graph_inputs(
            state["graph"], state["vocabulary"], None, device
        )
        if run.architecture == "mlp":
            graph_inputs["edge_index"] = graph_inputs[
                "edge_index"
            ][:, :0]
            graph_inputs["edge_type"] = graph_inputs["edge_type"][:0]
            graph_inputs["homogeneous_edge_index"] = graph_inputs[
                "edge_index"
            ]
            graph_inputs["edge_index_dict"] = {
                r: v[:, :0]
                for r, v in graph_inputs["edge_index_dict"].items()
            }

        model = Ranker(
            run.architecture,
            graph_inputs["counts"],
            state["graph"].metadata(),
            len(state["vocabulary"]),
            len(state["candidates"]),
            0 if run.architecture == "mlp" else 2,
            run.drug_encoding,
        ).to(device)
        model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )
        model.eval()

        with torch.no_grad():
            scores = model(
                state["test_drugs"].to(device),
                state["molecular"],
                state["available"],
                graph_inputs,
                state["candidates"].to(device),
            ).cpu()

        metrics, drug_rows = evaluate_candidate_ranking(
            state["test_drugs"],
            state["candidates"],
            scores,
            state["positives"],
        )

        label = {
            "architecture": run.architecture,
            "condition": run.condition,
            "drug_encoding": run.drug_encoding,
            "seed": run.seed,
        }
        rows.append({
            **label,
            "checkpoint_epoch": checkpoint["epoch"],
            "evaluated_drugs": metrics["evaluated_drugs"],
            "positive_pairs": metrics["positive_pairs"],
            **summarise(metrics),
        })

        for drug_row in drug_rows:
            per_drug_rows.append({
                **label,
                **drug_row,
                "has_drug_drug_context": (
                    drug_row["drug_id"] in state["context"]
                ),
            })

        print(
            f"{run.architecture:<6} {run.condition:<9} "
            f"{run.drug_encoding:<9} seed {run.seed:>3}  "
            f"MRR {metrics['MRR']:.4f}  "
            f"pair-MRR {metrics['pair_MRR_micro']:.4f}"
        )

    if not rows:
        raise SystemExit("No checkpoints found.")

    baseline_rows = []
    for (condition, seed), state in cache.items():
        if condition != "strict":
            continue
        node_index = pd.read_csv(
            Path(f"artifacts/pyg/v6_{condition}")
            / f"seed_{seed}" / "node_index.csv",
            dtype={
                "node_key": str,
                "node_type": str,
                "local_id": int,
            },
        )
        prior = popularity_ranks(
            seed, state["candidates"], node_index
        )
        scores = prior.repeat(len(state["test_drugs"]), 1)
        metrics, _ = evaluate_candidate_ranking(
            state["test_drugs"],
            state["candidates"],
            scores,
            state["positives"],
        )
        baseline_rows.append({
            "architecture": "gene_popularity",
            "condition": "n/a",
            "drug_encoding": "n/a",
            "seed": seed,
            **summarise(metrics),
        })

    results = pd.DataFrame(rows)
    per_drug = pd.DataFrame(per_drug_rows)
    baseline = pd.DataFrame(baseline_rows)

    results.to_csv(out_dir / "per_seed_metrics.csv", index=False)
    per_drug.to_csv(
        out_dir / "per_drug_test_metrics.csv", index=False
    )
    if not baseline.empty:
        baseline.to_csv(
            out_dir / "popularity_baseline.csv", index=False
        )

    group = ["architecture", "condition", "drug_encoding"]
    summary = results.groupby(group)[
        [*PER_DRUG, *PER_PAIR]
    ].agg(["mean", "std"])
    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]
    summary.reset_index().to_csv(
        out_dir / "summary_metrics.csv", index=False
    )

    stratified = (
        per_drug.groupby([*group, "has_drug_drug_context"])
        .agg(drugs=("MRR", "size"), MRR=("MRR", "mean"))
        .reset_index()
    )
    stratified.to_csv(
        out_dir / "stratified_by_context.csv", index=False
    )

    print(f"\nskipped {skipped} runs without a checkpoint")
    print("\nmean held-out test MRR:")
    print(results.groupby(group)["MRR"].mean().round(4).to_string())
    if not baseline.empty:
        print(
            f"\ngene popularity prior: {baseline['MRR'].mean():.4f}"
        )
    print("\nby drug-drug context:")
    print(stratified.round(4).to_string(index=False))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
