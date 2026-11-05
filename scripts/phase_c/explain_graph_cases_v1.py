from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "scripts/phase_c")

from data_v1 import load_phase_c_seed
from ranking_v1 import evaluate_candidate_ranking
from train_string_gnn_v1 import StringGNNRanker
from train_rgcn_v1 import RGCNRanker, NODE_TYPES
from train_rgat_blocks8_v1 import RGATRanker
from train_hgt_v1 import HGTRanker

ROOT = Path("artifacts/phase_c")
SEED = 17
device = torch.device("cuda")
assert torch.cuda.is_available(), "Run inside a GPU allocation"

data = load_phase_c_seed(SEED)
graph = torch.load(
    ROOT / f"heterogeneous_view_v1/seed_{SEED}.pt",
    map_location="cpu", weights_only=False
)
manifest = json.loads(
    (ROOT / "heterogeneous_view_v1/manifest.json").read_text()
)
relations = [
    tuple(r) for r in manifest["relation_vocabulary"]
]
assert set(relations) == set(graph.edge_types)

candidate = data.candidate_gene_ids.cpu()
drugs = torch.unique(
    data.supervision["validation_positive"][0],
    sorted=True
).cpu()

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
x = x.to(device)

available = data.molecular_mask.to(device)
candidate_gpu = candidate.to(device)
drug_gpu = drugs.to(device)

counts = {t: graph[t].num_nodes for t in NODE_TYPES}

offsets = {}
cursor = 0
for t in NODE_TYPES:
    offsets[t] = cursor
    cursor += counts[t]

all_ei, all_et = [], []
edge_dict = {}

for rid, rel in enumerate(relations):
    src, _, dst = rel
    local = graph[rel].edge_index.to(device)
    edge_dict[rel] = local

    global_ei = local.clone()
    global_ei[0] += offsets[src]
    global_ei[1] += offsets[dst]

    all_ei.append(global_ei)
    all_et.append(torch.full(
        (local.size(1),), rid,
        dtype=torch.long, device=device
    ))

edge_index = torch.cat(all_ei, dim=1)
edge_type = torch.cat(all_et)

string_graph = data.graph
string_ei = torch.cat([
    string_graph[
        ("Gene", "STRING_functional", "Gene")
    ].edge_index,
    string_graph[
        ("Gene", "reverse_STRING_functional", "Gene")
    ].edge_index
], dim=1).to(device)

paths = {
    "GCN": "string_gnn_v1/seed_17/gcn/string/full30",
    "GraphSAGE": "string_gnn_v1/seed_17/sage/string/full30",
    "RGCN": "rgcn_v1/seed_17/heterogeneous/full30",
    "RGAT": "rgat_blocks8_v1/seed_17/heterogeneous/full30",
    "HGT": "hgt_v1/seed_17/heterogeneous/full30",
}

scores_by_model = {}
perturbed_scores = {}
graph_scores = {}

print("=== FIVE-MODEL VALIDATION INFERENCE ===", flush=True)

for name, folder in paths.items():
    ckpt = torch.load(
        ROOT / folder / "best_checkpoint.pt",
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["seed"] == SEED
    assert torch.equal(
        ckpt["candidate_gene_local_ids"].cpu(), candidate
    ), f"{name}: candidate order mismatch"

    if name in ("GCN", "GraphSAGE"):
        architecture = (
            "gcn" if name == "GCN" else "sage"
        )
        model = StringGNNRanker(
            architecture,
            counts["Gene"],
            len(candidate)
        ).to(device)
        arguments = (x[drug_gpu], string_ei, candidate_gpu)
    else:
        assert [
            tuple(r) for r in ckpt["relation_vocabulary"]
        ] == relations, f"{name}: relation order mismatch"

        if name == "RGCN":
            model = RGCNRanker(
                counts, len(relations), len(candidate)
            ).to(device)
        elif name == "RGAT":
            model = RGATRanker(
                counts, len(relations), len(candidate)
            ).to(device)
        else:
            model = HGTRanker(
                counts, graph.metadata(), len(candidate)
            ).to(device)

        if name == "HGT":
            arguments = (
                drug_gpu, x, available,
                edge_dict, candidate_gpu
            )
        else:
            arguments = (
                drug_gpu, x, available,
                edge_index, edge_type,
                candidate_gpu, offsets
            )

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        scores = model(*arguments).detach().cpu()

    assert scores.shape == (len(drugs), len(candidate))
    assert torch.isfinite(scores).all()

    metrics, _ = evaluate_candidate_ranking(
        drugs, candidate, scores,
        data.supervision["validation_positive"]
    )
    saved_mrr = ckpt["validation_metrics"]["MRR"]
    assert abs(metrics["MRR"] - saved_mrr) < 1e-5, (
        f"{name}: reconstructed MRR {metrics['MRR']} "
        f"differs from checkpoint {saved_mrr}"
    )

    scores_by_model[name] = scores.numpy()

    perturbed_scores[name] = {}
    with torch.no_grad():
        for intervention in ("no_fingerprints", "no_descriptors"):
            altered = x.clone()
            if intervention == "no_fingerprints":
                altered[:, :2048] = 0
            else:
                altered[:, 2048:] = 0

            if name in ("GCN", "GraphSAGE"):
                altered_args = (
                    altered[drug_gpu], string_ei, candidate_gpu
                )
            elif name == "HGT":
                altered_args = (
                    drug_gpu, altered, available,
                    edge_dict, candidate_gpu
                )
            else:
                altered_args = (
                    drug_gpu, altered, available,
                    edge_index, edge_type,
                    candidate_gpu, offsets
                )

            result = model(*altered_args).detach().cpu().numpy()
            assert np.isfinite(result).all()
            perturbed_scores[name][intervention] = result


    print(
        f"{name:10s} reconstructed MRR="
        f"{metrics['MRR']:.4f} PASS",
        flush=True
    )


    graph_scores[name] = {}

    with torch.no_grad():
        if name in ("GCN", "GraphSAGE"):
            empty = string_ei[:, :0]
            changed = model(
                x[drug_gpu], empty, candidate_gpu
            ).detach().cpu().numpy()
            graph_scores[name]["without_STRING"] = changed

        else:
            for source in ("ClinPGx", "STRING", "Reactome"):
                if name == "HGT":
                    changed_edges = {
                        rel: (
                            ei[:, :0] if source in rel[1] else ei
                        )
                        for rel, ei in edge_dict.items()
                    }
                    changed = model(
                        drug_gpu, x, available,
                        changed_edges, candidate_gpu
                    )
                else:
                    remove_ids = [
                        rid for rid, rel in enumerate(relations)
                        if source in rel[1]
                    ]
                    keep = torch.ones_like(
                        edge_type, dtype=torch.bool
                    )
                    for rid in remove_ids:
                        keep &= edge_type != rid

                    changed = model(
                        drug_gpu, x, available,
                        edge_index[:, keep],
                        edge_type[keep],
                        candidate_gpu, offsets
                    )

                changed = changed.detach().cpu().numpy()
                assert np.isfinite(changed).all()
                graph_scores[name][f"without_{source}"] = changed

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

names = list(paths)
n_drugs, n_genes = scores_by_model["RGCN"].shape

# Deterministic full-ranking positions for each model.
ranks = {}
top1 = {}

for name in names:
    matrix = scores_by_model[name]
    order = np.argsort(-matrix, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[
        np.arange(n_drugs)[:, None], order
    ] = np.arange(1, n_genes + 1)[None, :]
    ranks[name] = rank
    top1[name] = order[:, 0]

# Case 1: strongest top-1 agreement.
agreement = []
for i in range(n_drugs):
    counts_top = Counter(
        int(top1[m][i]) for m in names
    )
    col, votes = sorted(
        counts_top.items(),
        key=lambda z: (-z[1], z[0])
    )[0]
    agreement.append((votes, i, col))

votes, i1, c1 = sorted(
    agreement, key=lambda z: (-z[0], z[1])
)[0]

# Case 2: maximum diversity in top-1 choices.
i2 = sorted(
    (i for i in range(n_drugs) if i != i1),
    key=lambda i: (
        -len(set(int(top1[m][i]) for m in names)),
        i
    )
)[0]
c2 = int(top1["RGCN"][i2])

# Case 3: strongest rank disagreement for a gene
# appearing in at least two models' top-10 rankings.
options = []
for i in range(n_drugs):
    if i in (i1, i2):
        continue
    for c in range(n_genes):
        rr = [int(ranks[m][i, c]) for m in names]
        if sum(r <= 10 for r in rr) >= 2:
            options.append((
                max(rr) - min(rr), i, c
            ))

if options:
    _, i3, c3 = sorted(
        options, key=lambda z: (-z[0], z[1], z[2])
    )[0]
else:
    i3 = next(
        i for i in range(n_drugs)
        if i not in (i1, i2)
    )
    c3 = int(top1["HGT"][i3])

index = pd.read_csv(
    "artifacts/pyg/v5_conservative_seed17_v2/node_index.csv",
    dtype={"node_key": str, "node_type": str, "local_id": int}
)
lookup = {
    (r.node_type, r.local_id): r.node_key
    for r in index.itertuples(index=False)
}

choices = [
    ("top1_agreement", i1, c1),
    ("top1_disagreement", i2, c2),
    ("rank_disagreement", i3, c3)
]

rows = []

for label, i, col in choices:
    drug_id = int(drugs[i])
    gene_id = int(candidate[col])
    drug_key = lookup[("Chemical", drug_id)]
    gene_key = lookup[("Gene", gene_id)]

    print(f"\n=== {label.upper()} ===")
    print("Drug:", drug_key)
    print("Gene:", gene_key)

    for name in names:
        score = float(scores_by_model[name][i, col])
        rank = int(ranks[name][i, col])

        rows.append({
            "selection": label,
            "drug_node": drug_key,
            "gene_node": gene_key,
            "drug_local_id": drug_id,
            "gene_local_id": gene_id,
            "model": name,
            "rank": rank,
            "score": score
        })

        print(
            f"{name:10s} rank={rank:4d} "
            f"score={score:.4f}"
        )

explanation_rows = []

for label, i, col in choices:
    for name in names:
        baseline = scores_by_model[name][i]
        baseline_rank = int(ranks[name][i, col])

        for intervention in ("no_fingerprints", "no_descriptors"):
            changed = perturbed_scores[name][intervention][i]
            changed_rank = int(
                1 + np.sum(changed > changed[col])
                + np.sum(
                    (changed == changed[col])
                    & (np.arange(len(changed)) < col)
                )
            )

            explanation_rows.append({
                "case": label,
                "drug_node": lookup[("Chemical", int(drugs[i]))],
                "gene_node": lookup[("Gene", int(candidate[col]))],
                "model": name,
                "intervention": intervention,
                "original_rank": baseline_rank,
                "perturbed_rank": changed_rank,
                "rank_change": changed_rank - baseline_rank,
                "score_change": float(changed[col] - baseline[col])
            })

explanation_path = ROOT / "cross_model_case_explanations_graph_run_v1.csv"
if explanation_path.exists():
    raise FileExistsError(explanation_path)

pd.DataFrame(explanation_rows).to_csv(
    explanation_path, index=False
)

print("\\n=== PREDICTION-LEVEL FEATURE PERTURBATIONS ===")
for row in explanation_rows:
    print(
        f"{row['case']:20s} {row['model']:10s} "
        f"{row['intervention']:16s} "
        f"rank {row['original_rank']} -> "
        f"{row['perturbed_rank']}"
    )
print("Saved:", explanation_path)


graph_rows = []

for label, i, col in choices:
    for name in names:
        original = scores_by_model[name][i]
        original_rank = int(ranks[name][i, col])

        for intervention, matrix in graph_scores[name].items():
            changed = matrix[i]
            changed_rank = int(
                1 + np.sum(changed > changed[col])
                + np.sum(
                    (changed == changed[col])
                    & (np.arange(len(changed)) < col)
                )
            )

            graph_rows.append({
                "case": label,
                "model": name,
                "drug_node": lookup[
                    ("Chemical", int(drugs[i]))
                ],
                "gene_node": lookup[
                    ("Gene", int(candidate[col]))
                ],
                "intervention": intervention,
                "original_rank": original_rank,
                "perturbed_rank": changed_rank,
                "rank_change": changed_rank - original_rank,
                "score_change": float(
                    changed[col] - original[col]
                )
            })

report = ROOT / "cross_model_graph_explanations_v1.csv"
if report.exists():
    raise FileExistsError(report)

pd.DataFrame(graph_rows).to_csv(report, index=False)

print("\\n=== GRAPH CONTRIBUTION TO SELECTED PREDICTIONS ===")
for r in graph_rows:
    print(
        f"{r['case']:20s} {r['model']:10s} "
        f"{r['intervention']:18s} "
        f"rank {r['original_rank']} -> "
        f"{r['perturbed_rank']}"
    )

print("Saved:", report)

out = ROOT / "cross_model_cases_explained_v1.csv"
if out.exists():
    raise FileExistsError(
        f"Refusing to overwrite {out}"
    )

pd.DataFrame(rows).to_csv(out, index=False)

print("\nSaved:", out)
print("Cases:", len(choices))
print("Models:", len(names))
print("No test labels accessed.")
print("SUCCESS: Cross-model cases selected.")
