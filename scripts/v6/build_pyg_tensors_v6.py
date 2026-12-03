"""PyG tensors for both v6 split-graph conditions.

Relation vocabulary
-------------------
RGCN, RGAT and HGT index relations by position in a vocabulary.
The v5 chain derived that vocabulary per build and asserted it
was exactly 22. Under the connected condition the graph also
carries Chemical-to-Gene, Chemical-to-Variant and
Chemical-to-Haplotype relations, so the count is larger. The
vocabulary is therefore built once per condition, as the union
across all seeds, and every seed is a subset of it. A model
trained on seed 17 and one trained on seed 101 then agree on
what relation 9 means.

SSI-DDI subtypes are collapsed into a single SSI_DDI relation
and its reverse, exactly as the v5 heterogeneous view did.

Held-out labels
---------------
Supervision tensors carry train and validation pairs only. Test
labels are never loaded here and must be read from CSV at
evaluation time, which is what makes the test_labels_accessed
flag meaningful. Do not add a test partition to this script.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

SEEDS = (17, 29, 43, 71, 101)

MASTER = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
FEATURES = Path("data/processed/v5_molecular_features_v1")
SUPERVISION = Path("data/splits/v5_supervision_v1")

LABEL_CATEGORIES = ("positive", "explicit_negative", "ambiguous")
PARTITIONS = ("train", "validation")

DDI_FORWARD = ("Chemical", "SSI_DDI", "Chemical")
DDI_REVERSE = ("Chemical", "reverse_SSI_DDI", "Chemical")


def read_csv(path, **kwargs):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False, **kwargs
    )


def is_ddi(relation):
    src, name, dst = relation
    return (
        src == dst == "Chemical"
        and (
            name.startswith("SSI_DDI_type_")
            or name.startswith("reverse_SSI_DDI_type_")
        )
    )


def collapse(relation):
    """Fold SSI-DDI subtypes into one relation and its reverse."""
    if not is_ddi(relation):
        return relation
    if relation[1].startswith("reverse_"):
        return DDI_REVERSE
    return DDI_FORWARD


def relation_name(row):
    if row.source_database == "SSI-DDI":
        return f"SSI_DDI_type_{row.ddi_type}"
    if row.source_database == "STRING":
        return "STRING_functional"
    if row.source_database == "Reactome":
        return "Reactome_membership"
    return "ClinPGx_" + row.relation_family.replace(
        "__", "_to_"
    )


def load_molecular():
    index = read_csv(FEATURES / "drug_feature_index.csv")
    payload = np.load(FEATURES / "features.npz")
    fingerprints = payload["fingerprints"]
    descriptors = payload["descriptors_raw"]

    if not (
        len(index) == len(fingerprints) == len(descriptors)
    ):
        raise ValueError("Molecular feature tables disagree")
    if fingerprints.shape[1] != 2048:
        raise ValueError("Expected 2048 fingerprint bits")
    if descriptors.shape[1] != 9:
        raise ValueError("Expected 9 descriptors")

    return index, fingerprints, descriptors


def build_graph(nodes, edges, molecular):
    """Fine-grained HeteroData for one seed."""
    index, fingerprints, descriptors = molecular

    data = HeteroData()
    global_to_local = {}

    for kind, group in nodes.groupby("node_type", sort=True):
        keys = (
            group.sort_values("node_key")["node_key"].tolist()
        )
        data[kind].num_nodes = len(keys)
        data[kind].x = torch.ones(
            (len(keys), 1), dtype=torch.float32
        )
        for local_id, key in enumerate(keys):
            if key in global_to_local:
                raise ValueError(f"Duplicate node key: {key}")
            global_to_local[key] = (kind, local_id)

    chemical = (
        nodes[nodes["node_type"].eq("Chemical")]
        .sort_values("node_key")["node_key"]
        .tolist()
    )
    position = {key: i for i, key in enumerate(chemical)}

    morgan = torch.zeros(
        (len(chemical), 2048), dtype=torch.float32
    )
    descriptor = torch.zeros(
        (len(chemical), 9), dtype=torch.float32
    )
    available = torch.zeros(len(chemical), dtype=torch.bool)

    for i, key in enumerate(index["node_key"]):
        j = position[key]
        morgan[j] = torch.from_numpy(
            fingerprints[i].astype(np.float32)
        )
        descriptor[j] = torch.from_numpy(
            descriptors[i].astype(np.float32)
        )
        available[j] = True

    data["Chemical"].morgan_fp = morgan
    data["Chemical"].descriptors_raw = descriptor
    data["Chemical"].molecular_feature_available = available

    relations = {}
    for row in edges.itertuples(index=False):
        a_kind, a_idx = global_to_local[row.node_a]
        b_kind, b_idx = global_to_local[row.node_b]
        name = relation_name(row)
        forward = (a_kind, name, b_kind)
        reverse = (b_kind, "reverse_" + name, a_kind)
        relations.setdefault(forward, []).append((a_idx, b_idx))
        relations.setdefault(reverse, []).append((b_idx, a_idx))

    for edge_type, pairs in relations.items():
        edge_index = torch.tensor(
            pairs, dtype=torch.long
        ).t().contiguous()
        src, _, dst = edge_type
        if edge_index[0].max().item() >= data[src].num_nodes:
            raise ValueError(f"Source index out of range: {edge_type}")
        if edge_index[1].max().item() >= data[dst].num_nodes:
            raise ValueError(f"Target index out of range: {edge_type}")
        data[edge_type].edge_index = edge_index

    total = sum(
        int(data[t].edge_index.shape[1]) for t in data.edge_types
    )
    if total != 2 * len(edges):
        raise ValueError(
            f"Edge count mismatch: {total} vs {2 * len(edges)}"
        )

    return data, global_to_local, int(available.sum())


def apply_vocabulary(graph, vocabulary):
    """Collapse DDI subtypes onto a fixed relation vocabulary."""
    derived = HeteroData()

    for node_type in graph.node_types:
        for key, value in graph[node_type].items():
            derived[node_type][key] = (
                value.clone()
                if isinstance(value, torch.Tensor) else value
            )

    collected = {relation: [] for relation in vocabulary}
    for relation in graph.edge_types:
        target = collapse(relation)
        if target not in collected:
            raise ValueError(
                f"{relation} maps outside the vocabulary"
            )
        collected[target].append(graph[relation].edge_index)

    before = Counter()
    for relation in graph.edge_types:
        before[collapse(relation)] += int(
            graph[relation].edge_index.shape[1]
        )

    for relation, parts in collected.items():
        if parts:
            edge_index = torch.cat(parts, dim=1)
        else:
            edge_index = torch.zeros(
                (2, 0), dtype=torch.long
            )
        derived[relation].edge_index = edge_index
        if int(edge_index.shape[1]) != before[relation]:
            raise ValueError(
                f"Lost edges collapsing {relation}"
            )

    return derived


def build_supervision(global_to_local, seed):
    drugs = {
        key: local
        for key, (kind, local) in global_to_local.items()
        if kind == "Chemical"
    }
    genes = {
        key: local
        for key, (kind, local) in global_to_local.items()
        if kind == "Gene"
    }

    candidates = read_csv(
        SUPERVISION / "candidate_genes.csv"
    )["gene_node"].tolist()
    candidate_ids = [genes[g] for g in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Duplicate candidate gene ids")

    payload = {
        "candidate_gene_local_ids": torch.tensor(
            candidate_ids, dtype=torch.long
        )
    }
    counts = {}

    for partition in PARTITIONS:
        for category in LABEL_CATEGORIES:
            frame = read_csv(
                SUPERVISION / f"seed_{seed}"
                / f"{partition}_{category}.csv"
            )
            pairs = torch.stack([
                torch.tensor(
                    [drugs[k] for k in frame["drug_node"]],
                    dtype=torch.long,
                ),
                torch.tensor(
                    [genes[k] for k in frame["gene_node"]],
                    dtype=torch.long,
                ),
            ])
            key = f"{partition}_{category}"
            payload[key] = pairs
            counts[key] = len(frame)

    return payload, counts, len(candidate_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=["strict", "connected"],
        required=True,
    )
    parser.add_argument("--splits", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    context = Path(
        args.splits
        or f"artifacts/split_graphs/v6_{args.condition}"
    )
    out_dir = Path(
        args.out or f"artifacts/pyg/v6_{args.condition}"
    )
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}")

    nodes = read_csv(MASTER / "nodes.csv")
    molecular = load_molecular()

    print("=" * 64)
    print(f"V6 PYG TENSORS: {args.condition.upper()}")
    print("=" * 64)
    print(f"context: {context}\n")

    graphs, mappings, edge_counts = {}, {}, {}
    union = set()

    for seed in SEEDS:
        edges = read_csv(
            context / f"seed_{seed}"
            / "training_message_passing_edges.csv"
        )
        graph, mapping, with_features = build_graph(
            nodes, edges, molecular
        )
        graphs[seed] = graph
        mappings[seed] = mapping
        edge_counts[seed] = len(edges)
        union.update(
            collapse(r) for r in graph.edge_types
        )
        print(
            f"seed {seed:>3}  edges {len(edges):>7}  "
            f"relations {len(graph.edge_types):>3}  "
            f"chemicals with features {with_features}"
        )

    vocabulary = sorted(union)
    print(f"\nrelation vocabulary: {len(vocabulary)} relations")

    chem_bio = [
        r for r in vocabulary
        if ("Chemical" in (r[0], r[2])) and r[0] != r[2]
    ]
    print(
        f"  chemical-to-biology relations: {len(chem_bio)}"
    )
    for relation in chem_bio:
        print(f"    {relation[0]} -{relation[1]}-> {relation[2]}")

    out_dir.mkdir(parents=True)
    summaries = []

    for seed in SEEDS:
        derived = apply_vocabulary(graphs[seed], vocabulary)
        payload, counts, n_candidates = build_supervision(
            mappings[seed], seed
        )

        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir()
        torch.save(derived, seed_dir / "heterodata.pt")
        torch.save(payload, seed_dir / "supervision.pt")

        pd.DataFrame(
            [
                {
                    "node_key": key,
                    "node_type": kind,
                    "local_id": local,
                }
                for key, (kind, local) in
                mappings[seed].items()
            ]
        ).to_csv(seed_dir / "node_index.csv", index=False)

        populated = sum(
            1 for r in vocabulary
            if int(derived[r].edge_index.shape[1]) > 0
        )
        summary = {
            "seed": seed,
            "condition": args.condition,
            "source_edges": edge_counts[seed],
            "directed_edges": 2 * edge_counts[seed],
            "relations_in_vocabulary": len(vocabulary),
            "relations_populated": populated,
            "candidate_genes": n_candidates,
            **counts,
        }
        summaries.append(summary)
        (seed_dir / "manifest.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )

        print(
            f"seed {seed:>3}  populated {populated:>3}/"
            f"{len(vocabulary)}  "
            f"train+val pairs "
            f"{sum(v for k, v in counts.items()):>5}"
        )

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "condition": args.condition,
                "context": str(context),
                "seeds": list(SEEDS),
                "relation_vocabulary": [
                    list(r) for r in vocabulary
                ],
                "relation_count": len(vocabulary),
                "test_labels_included": False,
                "note": (
                    "Vocabulary is the union across seeds for "
                    "this condition. Relation ids are positions "
                    "in this list and are not comparable across "
                    "conditions."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    pd.DataFrame(summaries).to_csv(
        out_dir / "summary.csv", index=False
    )

    print(f"\nWrote {out_dir}")
    print(
        "Relation ids are positions in this condition's "
        "vocabulary; do not compare them across conditions."
    )


if __name__ == "__main__":
    main()
