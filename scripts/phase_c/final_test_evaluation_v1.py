from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, "scripts/phase_c")

from data_v1 import load_phase_c_seed, SEEDS
from ranking_v1 import evaluate_candidate_ranking
from train_string_gnn_v1 import StringGNNRanker
from train_rgcn_v1 import RGCNRanker, NODE_TYPES
from train_rgat_blocks8_v1 import RGATRanker
from train_hgt_v1 import HGTRanker

ROOT = Path("artifacts/phase_c")
LABEL_ROOT = Path("data/splits/v5_supervision_v1")
OUT = ROOT / "final_test_evaluation_v1"
MODELS = ("MLP", "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT")
METRICS = ("MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10")

class MolecularRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
        )
        self.gene_embeddings = nn.Embedding(1717, 128)
        self.gene_bias = nn.Parameter(torch.zeros(1717))

    def forward(self, drug_x):
        return (
            self.encoder(drug_x)
            @ self.gene_embeddings.weight.T
            + self.gene_bias
        )

def checkpoint_path(model, seed):
    if model == "MLP":
        folder = f"molecular_matched_v1/seed_{seed}"
    elif model in ("GCN", "GraphSAGE"):
        architecture = "gcn" if model == "GCN" else "sage"
        folder = (
            f"string_gnn_v1/seed_{seed}/"
            f"{architecture}/string/full30"
        )
    else:
        prefix = {
            "RGCN": "rgcn_v1",
            "RGAT": "rgat_blocks8_v1",
            "HGT": "hgt_v1"
        }[model]
        folder = f"{prefix}/seed_{seed}/heterogeneous/full30"
    return ROOT / folder / "best_checkpoint.pt"

def prepare_graph(seed, data, device):
    path = ROOT / f"heterogeneous_view_v1/seed_{seed}.pt"
    graph = torch.load(path, map_location="cpu", weights_only=False)
    manifest = json.loads(
        (ROOT / "heterogeneous_view_v1/manifest.json").read_text()
    )
    relations = [tuple(r) for r in manifest["relation_vocabulary"]]
    assert set(relations) == set(graph.edge_types)

    counts = {t: graph[t].num_nodes for t in NODE_TYPES}
    offsets = {}
    cursor = 0
    for t in NODE_TYPES:
        offsets[t] = cursor
        cursor += counts[t]

    edge_dict = {}
    global_edges = []
    edge_types = []

    for rid, relation in enumerate(relations):
        src, _, dst = relation
        local = graph[relation].edge_index.to(device)
        edge_dict[relation] = local
        global_ei = local.clone()
        global_ei[0] += offsets[src]
        global_ei[1] += offsets[dst]
        global_edges.append(global_ei)
        edge_types.append(torch.full(
            (local.size(1),), rid,
            dtype=torch.long, device=device
        ))

    string_graph = data.graph
    string_ei = torch.cat([
        string_graph[
            ("Gene", "STRING_functional", "Gene")
        ].edge_index,
        string_graph[
            ("Gene", "reverse_STRING_functional", "Gene")
        ].edge_index
    ], dim=1).to(device)

    return {
        "graph": graph,
        "relations": relations,
        "counts": counts,
        "offsets": offsets,
        "edge_dict": edge_dict,
        "edge_index": torch.cat(global_edges, dim=1),
        "edge_type": torch.cat(edge_types),
        "string_ei": string_ei
    }

def evaluate_seed(seed, device):
    data = load_phase_c_seed(seed)
    graph_inputs = prepare_graph(seed, data, device)
    candidate = data.candidate_gene_ids.cpu()
    candidate_gpu = candidate.to(device)

    x = data.molecular_x.clone()
    x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
    x = x.to(device)
    available = data.molecular_mask.to(device)

    validation_drugs = torch.unique(
        data.supervision["validation_positive"][0],
        sorted=True
    )
    test_drugs = torch.unique(data.test_drug_ids, sorted=True)

    assert len(candidate) == 1717
    assert bool(data.molecular_mask[test_drugs].all()), (
        "Some test drugs have no molecular features"
    )

    label_path = (
        LABEL_ROOT / f"seed_{seed}/test_positive.csv"
    )
    if not label_path.is_file():
        raise FileNotFoundError(
            f"Test-positive labels not found: {label_path}"
        )

    # Test labels are read only after evaluation setup is fixed.
    frame = pd.read_csv(label_path, dtype=str)
    assert {"drug_node", "gene_node"} <= set(frame.columns)

    index = pd.read_csv(
        f"artifacts/pyg/v5_conservative_seed{seed}_v2/"
        "node_index.csv",
        dtype=str
    )
    drug_map = {
        r.node_key: int(r.local_id)
        for r in index.itertuples(index=False)
        if r.node_type == "Chemical"
    }
    gene_map = {
        r.node_key: int(r.local_id)
        for r in index.itertuples(index=False)
        if r.node_type == "Gene"
    }

    test_positive = torch.tensor([
        [drug_map[k] for k in frame.drug_node],
        [gene_map[k] for k in frame.gene_node]
    ], dtype=torch.long)

    assert set(test_positive[0].tolist()) <= set(test_drugs.tolist())
    assert set(test_positive[1].tolist()) <= set(candidate.tolist())
    assert len(frame) > 0

    rows = []

    for name in MODELS:
        ckpt = torch.load(
            checkpoint_path(name, seed),
            map_location="cpu",
            weights_only=False
        )

        assert ckpt["seed"] == seed
        assert torch.equal(
            ckpt["candidate_gene_local_ids"].cpu(), candidate
        ), f"{name}: candidate ordering mismatch"

        if name == "MLP":
            model = MolecularRanker().to(device)
        elif name in ("GCN", "GraphSAGE"):
            model = StringGNNRanker(
                "gcn" if name == "GCN" else "sage",
                graph_inputs["counts"]["Gene"],
                len(candidate)
            ).to(device)
        elif name == "RGCN":
            model = RGCNRanker(
                graph_inputs["counts"],
                len(graph_inputs["relations"]),
                len(candidate)
            ).to(device)
        elif name == "RGAT":
            model = RGATRanker(
                graph_inputs["counts"],
                len(graph_inputs["relations"]),
                len(candidate)
            ).to(device)
        else:
            model = HGTRanker(
                graph_inputs["counts"],
                graph_inputs["graph"].metadata(),
                len(candidate)
            ).to(device)

        if name in ("RGCN", "RGAT", "HGT"):
            assert [
                tuple(r) for r in ckpt["relation_vocabulary"]
            ] == graph_inputs["relations"]

        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        def predict(drugs):
            drugs = drugs.to(device)
            if name == "MLP":
                return model(x[drugs])
            if name in ("GCN", "GraphSAGE"):
                return model(
                    x[drugs], graph_inputs["string_ei"],
                    candidate_gpu
                )
            if name == "HGT":
                return model(
                    drugs, x, available,
                    graph_inputs["edge_dict"], candidate_gpu
                )
            return model(
                drugs, x, available,
                graph_inputs["edge_index"],
                graph_inputs["edge_type"],
                candidate_gpu,
                graph_inputs["offsets"]
            )

        with torch.no_grad():
            val_scores = predict(validation_drugs).cpu()
            val_metrics, _ = evaluate_candidate_ranking(
                validation_drugs, candidate, val_scores,
                data.supervision["validation_positive"]
            )

            expected = ckpt["validation_metrics"]["MRR"]
            assert abs(val_metrics["MRR"] - expected) < 1e-5, (
                f"{name}, seed {seed}: validation mismatch "
                f"{val_metrics['MRR']} vs {expected}"
            )

            test_scores = predict(test_drugs).cpu()

        test_metrics, _ = evaluate_candidate_ranking(
            test_drugs, candidate, test_scores, test_positive
        )

        rows.append({
            "seed": seed,
            "model": name,
            "checkpoint_epoch": ckpt["epoch"],
            "validation_MRR": val_metrics["MRR"],
            **test_metrics
        })

        print(
            f"Seed {seed:3d} | {name:10s} | "
            f"test MRR={test_metrics['MRR']:.4f} | "
            f"evaluated={test_metrics['evaluated_drugs']}/"
            f"{test_metrics['total_drugs']}",
            flush=True
        )

        del model
        torch.cuda.empty_cache()

    return rows

def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert not OUT.exists(), f"Refusing to overwrite {OUT}"

    # Complete preflight before reading any held-out labels.
    missing = [
        str(checkpoint_path(model, seed))
        for seed in SEEDS
        for model in MODELS
        if not checkpoint_path(model, seed).is_file()
    ]
    missing += [
        str(LABEL_ROOT / f"seed_{seed}/test_positive.csv")
        for seed in SEEDS
        if not (
            LABEL_ROOT / f"seed_{seed}/test_positive.csv"
        ).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing evaluation inputs:\n" + "\n".join(missing)
        )

    device = torch.device("cuda")
    all_rows = []

    for seed in SEEDS:
        all_rows.extend(evaluate_seed(seed, device))

    results = pd.DataFrame(all_rows)

    summary = results.groupby("model", sort=False).agg({
        metric: ["mean", "std"] for metric in METRICS
    })
    summary.columns = [
        f"{metric}_{stat}" for metric, stat in summary.columns
    ]
    summary = summary.reset_index()

    # Only create the output directory after all runs succeed.
    OUT.mkdir(parents=True)
    results.to_csv(OUT / "per_seed_metrics.csv", index=False)
    summary.to_csv(OUT / "summary_metrics.csv", index=False)

    print("\n=== FINAL HELD-OUT TEST SUMMARY ===")
    print(summary.to_string(index=False))
    print("\nSaved:", OUT)

if __name__ == "__main__":
    main()
