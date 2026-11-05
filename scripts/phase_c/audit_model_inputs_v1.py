from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

SEEDS = [17, 29, 43, 71, 101]
ROOT = Path("artifacts/pyg")
FEATURE_ROOT = Path("data/processed/v5_molecular_features_v1")
SPLIT_ROOT = Path("data/splits/v5_cold_drug_v1")
REPORT = Path("artifacts/phase_c/input_contract_v1.json")

def read_csv(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

def require(condition, message):
    if not condition:
        raise AssertionError(message)

feature_index = read_csv(
    FEATURE_ROOT / "drug_feature_index.csv"
)

with np.load(FEATURE_ROOT / "features.npz") as data:
    fingerprints = data["fingerprints"]
    descriptors = data["descriptors_raw"]

require(
    fingerprints.shape == (947, 2048),
    "Unexpected fingerprint dimensions"
)
require(
    descriptors.shape == (947, 9),
    "Unexpected descriptor dimensions"
)
require(
    np.isfinite(descriptors).all(),
    "Non-finite molecular descriptors"
)
require(
    np.isfinite(fingerprints).all(),
    "Non-finite molecular fingerprints"
)

require(
    feature_index.node_key.is_unique,
    "Duplicate molecular feature identifiers"
)

summary = []
reference_index = None
reference_candidates = None

for seed in SEEDS:
    graph_dir = ROOT / f"v5_conservative_seed{seed}_v2"
    sup_dir = ROOT / (
        f"v5_conservative_seed{seed}_supervision_v1"
    )

    graph = torch.load(
        graph_dir / "heterodata.pt",
        map_location="cpu",
        weights_only=False
    )
    supervision = torch.load(
        sup_dir / "supervision.pt",
        map_location="cpu",
        weights_only=False
    )

    index = read_csv(graph_dir / "node_index.csv")
    index["local_id"] = index["local_id"].astype(int)

    index = index.sort_values(
        ["node_type", "local_id"]
    ).reset_index(drop=True)

    if reference_index is None:
        reference_index = index.copy()
    else:
        require(
            index.equals(reference_index),
            f"Node indexing differs for seed {seed}"
        )

    split = read_csv(
        SPLIT_ROOT / f"seed_{seed}.csv"
    )

    require(len(split) == 947, "Wrong drug count")
    require(split.node_key.is_unique, "Duplicate drugs")

    partitions = {
        p: set(split.loc[split["split"] == p, "node_key"])
        for p in ["train", "validation", "test"]
    }

    require(
        not (partitions["train"] & partitions["validation"]),
        "Train-validation overlap"
    )
    require(
        not (partitions["train"] & partitions["test"]),
        "Train-test overlap"
    )
    require(
        not (partitions["validation"] & partitions["test"]),
        "Validation-test overlap"
    )

    require(
        set(split.node_key) == set(feature_index.node_key),
        "Split-feature drug mismatch"
    )

    chem = index[index.node_type == "Chemical"]
    gene = index[index.node_type == "Gene"]

    chemical_map = dict(zip(
        chem.node_key, chem.local_id
    ))
    gene_map = dict(zip(
        gene.node_key, gene.local_id
    ))

    require(
        len(chemical_map) == 1341,
        "Wrong chemical node count"
    )
    require(
        len(gene_map) == 4555,
        "Wrong gene node count"
    )

    availability = graph[
        "Chemical"
    ].molecular_feature_available

    require(
        availability.dtype == torch.bool,
        "Incorrect feature mask dtype"
    )

    expected_feature_ids = {
        chemical_map[key]
        for key in feature_index.node_key
    }

    actual_feature_ids = set(
        torch.where(availability)[0].tolist()
    )

    require(
        expected_feature_ids == actual_feature_ids,
        "Molecular features misaligned"
    )

    candidates = supervision[
        "candidate_gene_local_ids"
    ].tolist()

    require(
        len(candidates) == 1717,
        "Wrong candidate gene count"
    )
    require(
        len(set(candidates)) == 1717,
        "Duplicate candidate genes"
    )

    if reference_candidates is None:
        reference_candidates = candidates
    else:
        require(
            candidates == reference_candidates,
            "Candidate ordering changed between seeds"
        )

    require(
        all(0 <= g < 4555 for g in candidates),
        "Candidate gene index out of bounds"
    )

    candidate_set = set(candidates)
    local_to_chemical = {
        v: k for k, v in chemical_map.items()
    }

    annotated = {}
    counts = {}

    for partition in ["train", "validation"]:
        for category in [
            "positive", "explicit_negative", "ambiguous"
        ]:
            key = f"{partition}_{category}"

            require(
                key in supervision,
                f"Missing supervision: {key}"
            )

            pairs = supervision[key]

            require(
                pairs.ndim == 2 and pairs.shape[0] == 2,
                f"Invalid pair tensor: {key}"
            )

            pair_set = set(map(
                tuple, pairs.T.tolist()
            ))

            require(
                len(pair_set) == pairs.shape[1],
                f"Duplicate pairs: {key}"
            )

            for drug_id, gene_id in pair_set:
                require(
                    0 <= drug_id < 1341,
                    f"Invalid drug index: {key}"
                )
                require(
                    gene_id in candidate_set,
                    f"Invalid gene index: {key}"
                )
                require(
                    local_to_chemical[drug_id]
                    in partitions[partition],
                    f"Drug partition mismatch: {key}"
                )

            annotated[key] = pair_set
            counts[key] = len(pair_set)

    keys = list(annotated)

    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            require(
                not (annotated[a] & annotated[b]),
                f"Overlapping labels: {a}, {b}"
            )

    # All confirmed and ambiguous training annotations
    # are excluded from unknown comparison sampling.
    blocked = {}
    for category in [
        "positive", "explicit_negative", "ambiguous"
    ]:
        for drug, gene_id in annotated[
            f"train_{category}"
        ]:
            blocked.setdefault(drug, set()).add(gene_id)

    train_positive_drugs = {
        d for d, _ in annotated["train_positive"]
    }

    available_counts = [
        len(candidate_set - blocked.get(d, set()))
        for d in train_positive_drugs
    ]

    require(
        all(v >= 16 for v in available_counts),
        "Insufficient unlabelled ranking candidates"
    )

    # PyG edge tensor structural checks.
    directed_edges = 0
    for relation in graph.edge_types:
        ei = graph[relation].edge_index
        require(
            ei.ndim == 2 and ei.shape[0] == 2,
            f"Invalid edge tensor: {relation}"
        )
        if ei.numel():
            require(
                int(ei.min()) >= 0
                and int(ei[0].max()) <
                    graph[relation[0]].num_nodes
                and int(ei[1].max()) <
                    graph[relation[2]].num_nodes,
                f"Out-of-range edges: {relation}"
            )
        directed_edges += ei.shape[1]

    record = {
        "seed": seed,
        "train_drugs": len(partitions["train"]),
        "validation_drugs": len(partitions["validation"]),
        "test_drugs": len(partitions["test"]),
        "train_positives": counts["train_positive"],
        "validation_positives":
            counts["validation_positive"],
        "candidate_genes": len(candidates),
        "min_unknown_candidates_per_train_drug":
            int(min(available_counts)),
        "directed_edges": int(directed_edges),
        "typed_relations": len(graph.edge_types),
        "status": "PASS"
    }

    summary.append(record)

    print(
        f"Seed {seed}: PASS | "
        f"train positives={record['train_positives']} | "
        f"edges={directed_edges} | "
        f"relations={len(graph.edge_types)}"
    )

print("\n=== PHASE C INPUT CONTRACT ===")
print(pd.DataFrame(summary).to_string(index=False))

# Audits are read-only with respect to source datasets.
# Create a separate report without overwriting existing work.
if REPORT.exists():
    raise FileExistsError(REPORT)

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(
    json.dumps({
        "version": "phase_c_input_contract_v1",
        "seeds": SEEDS,
        "fingerprint_bits": 2048,
        "descriptor_count": 9,
        "candidate_gene_count": 1717,
        "supervision_policy": (
            "Keep positive, explicit-negative, ambiguous "
            "and unlabelled relationships distinct"
        ),
        "test_supervision_loaded": False,
        "results": summary
    }, indent=2) + "\n"
)

print("\nSaved:", REPORT)
print("SUCCESS: Phase C input contract verified.")
