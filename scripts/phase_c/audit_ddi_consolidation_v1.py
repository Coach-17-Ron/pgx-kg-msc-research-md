from pathlib import Path
import pandas as pd
import torch

SEEDS = [17, 29, 43, 71, 101]

for seed in SEEDS:
    folder = Path(
        f"artifacts/pyg/v5_conservative_seed{seed}_v2"
    )

    graph = torch.load(
        folder / "heterodata.pt",
        map_location="cpu",
        weights_only=False
    )

    node_index = pd.read_csv(folder / "node_index.csv")
    split = pd.read_csv(
        f"data/splits/v5_cold_drug_v1/seed_{seed}.csv"
    )

    chemical = node_index[
        node_index.node_type == "Chemical"
    ]

    lookup = dict(zip(
        chemical.node_key,
        chemical.local_id.astype(int)
    ))

    heldout_keys = split.loc[
        split["split"].isin(["validation", "test"]),
        "node_key"
    ]

    heldout_ids = {
        lookup[key] for key in heldout_keys
    }

    ddi_relations = [
        rel for rel in graph.edge_types
        if rel[0] == "Chemical"
        and rel[2] == "Chemical"
        and (
            rel[1].startswith("SSI_DDI_type_")
            or rel[1].startswith("reverse_SSI_DDI_type_")
        )
    ]

    forward = [
        rel for rel in ddi_relations
        if rel[1].startswith("SSI_DDI_type_")
    ]

    reverse = [
        rel for rel in ddi_relations
        if rel[1].startswith("reverse_")
    ]

    ddi_edges = sum(
        graph[rel].edge_index.shape[1]
        for rel in ddi_relations
    )

    # Check held-out chemical incidence across ALL
    # relations, not just SSI-DDI.
    incident_relations = []
    incident_edges = 0

    heldout = torch.tensor(
        sorted(heldout_ids), dtype=torch.long
    )

    for relation in graph.edge_types:
        src, _, dst = relation
        edges = graph[relation].edge_index
        mask = torch.zeros(
            edges.shape[1], dtype=torch.bool
        )

        if src == "Chemical":
            mask |= torch.isin(edges[0], heldout)

        if dst == "Chemical":
            mask |= torch.isin(edges[1], heldout)

        count = int(mask.sum())

        if count:
            incident_relations.append(
                (relation, count)
            )
            incident_edges += count

    # Verify corresponding reverse edge stores.
    reverse_errors = []

    for relation in forward:
        name = relation[1]
        rev = (
            "Chemical",
            "reverse_" + name,
            "Chemical"
        )

        if rev not in graph.edge_types:
            reverse_errors.append(
                f"Missing reverse: {name}"
            )
            continue

        edge_fwd = graph[relation].edge_index
        edge_rev = graph[rev].edge_index

        forward_set = set(map(
            tuple, edge_fwd.T.tolist()
        ))
        reverse_set = set(map(
            tuple, edge_rev.T.tolist()
        ))

        expected = {
            (b, a) for a, b in forward_set
        }

        if expected != reverse_set:
            reverse_errors.append(
                f"Reverse mismatch: {name}"
            )

    print(f"\n=== SEED {seed} ===")
    print("SSI-DDI forward types:", len(forward))
    print("SSI-DDI reverse types:", len(reverse))
    print("SSI-DDI directed edges:", ddi_edges)
    print("Held-out drugs:", len(heldout_ids))
    print("Held-out incident edges:", incident_edges)
    print("Reverse relation errors:", len(reverse_errors))

    if incident_relations:
        print("WARNING: Held-out drug connectivity detected")
        for relation, count in incident_relations[:10]:
            print(" ", relation, count)

    if reverse_errors:
        for message in reverse_errors[:10]:
            print(" ", message)

    if incident_edges or reverse_errors:
        raise RuntimeError(
            f"Seed {seed} requires review before consolidation"
        )

print("\nSUCCESS: DDI consolidation readiness verified.")
