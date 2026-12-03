"""Split-specific message-passing graphs, version 6.

Why this script exists
----------------------
The v5 pipeline built its message-passing graphs in three steps:

    build_v5_masked_graphs.py        drop every edge incident to a
                                     validation or test chemical
    remove_target_edges_v1.py        drop ALL ClinPGx Chemical-Gene
                                     edges, training ones included
    build_conservative_context_v1.py drop ClinPGx Chemical-Variant
                                     and Chemical-Haplotype edges

Each step is defensible on its own. Together they remove every
relation family that connects a Chemical to a biological entity,
so the chemical nodes end up in a connected component of their
own. Checked on the committed seed-17 relation inventory:

    components over entity types:
        ['Chemical']
        ['Disease', 'Gene', 'Haplotype', 'Pathway', 'Variant']

No message can travel from the drug side to the gene side at any
depth, for any drug. Every model's drug representation is
therefore its molecular encoder output alone, the graph can only
reshape gene embeddings in a way shared by all drugs, and the
23k SSI-DDI edges cannot influence a score at all. That accounts
for the near-zero graph contributions reported in Objective 3.

This script rebuilds the split graphs under two conditions so
the effect of that choice can be measured rather than assumed.

Conditions
----------
strict
    Reproduces the v5 behaviour in one pass. Every edge incident
    to a held-out chemical is dropped, then every ClinPGx
    Chemical-Gene, Chemical-Variant and Chemical-Haplotype edge
    is dropped globally. The chemical component is disconnected.

connected
    Training-partition Chemical-Gene, Chemical-Variant and
    Chemical-Haplotype edges are retained as message-passing
    edges. Validation and test drugs keep NO edge to any
    biological entity, so they stay genuinely cold. They do keep
    their Chemical-Chemical edges, so a two-layer model can
    reach the gene side through a training drug.

Leakage argument for the connected condition
--------------------------------------------
A held-out drug contributes no annotation of its own: all of its
Chemical-to-biology edges are removed, which is asserted below.
What it gains is the context of training drugs it is related to,
which is the same kind of inductive signal a fingerprint already
supplies, and is the standard convention in link prediction,
where training edges serve as message-passing edges. Supervised
validation and test pairs are additionally asserted to be absent
from the retained edge set.

This is not a proof that no indirect path carries label
information. Run the indirect-path audits against the output
before relying on the connected condition.

Usage
-----
    python scripts/v6/build_split_graphs_v6.py \
        --condition strict

    python scripts/v6/build_split_graphs_v6.py \
        --condition connected

Refuses to overwrite an existing output directory.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

SEEDS = (17, 29, 43, 71, 101)

BIOLOGICAL = (
    "Gene", "Variant", "Haplotype", "Disease", "Pathway"
)

# Relation families that attach a drug to biology. These are the
# ones v5 removed globally and the connected condition keeps for
# training drugs.
ANNOTATION_PARTNERS = ("Gene", "Variant", "Haplotype")


def load_graph(graph_dir):
    nodes = pd.read_csv(
        graph_dir / "nodes.csv",
        dtype=str,
        keep_default_na=False,
    )
    edges = pd.read_csv(
        graph_dir / "edges.csv",
        dtype=str,
        keep_default_na=False,
    )

    if not nodes["node_key"].is_unique:
        raise ValueError("Duplicate node keys in master graph")
    if not edges["edge_id"].is_unique:
        raise ValueError("Duplicate edge ids in master graph")

    node_type = dict(zip(nodes["node_key"], nodes["node_type"]))

    a_type = edges["node_a"].map(node_type)
    b_type = edges["node_b"].map(node_type)
    if a_type.isna().any() or b_type.isna().any():
        raise ValueError("Edge endpoint missing from nodes.csv")

    edges = edges.assign(
        node_a_type=a_type, node_b_type=b_type
    )
    return nodes, edges


def classify(edges):
    """Flag the three edge classes the conditions act on."""
    a = edges["node_a_type"]
    b = edges["node_b_type"]

    chem_chem = a.eq("Chemical") & b.eq("Chemical")

    chem_bio = (
        (a.eq("Chemical") & b.isin(BIOLOGICAL))
        | (b.eq("Chemical") & a.isin(BIOLOGICAL))
    )

    annotation = (
        (a.eq("Chemical") & b.isin(ANNOTATION_PARTNERS))
        | (b.eq("Chemical") & a.isin(ANNOTATION_PARTNERS))
    )

    return chem_chem, chem_bio, annotation


def load_supervision(supervision_dir, seed):
    """Held-out labelled pairs, for the leakage assertion."""
    frames = []
    folder = supervision_dir / f"seed_{seed}"
    for partition in ("validation", "test"):
        for category in (
            "positive", "explicit_negative", "ambiguous"
        ):
            path = folder / f"{partition}_{category}.csv"
            if path.is_file():
                frames.append(
                    pd.read_csv(path, dtype=str)
                )
    if not frames:
        return set()
    frame = pd.concat(frames)
    return set(
        zip(frame["drug_node"], frame["gene_node"])
    )


def build_seed(edges, split, condition, held_out_pairs):
    """Return retained edges and an audit record for one seed."""
    held_out = set(
        split.loc[
            split["split"].isin(["validation", "test"]),
            "node_key",
        ]
    )
    training = set(
        split.loc[split["split"].eq("train"), "node_key"]
    )
    if not held_out.isdisjoint(training):
        raise ValueError("A drug is in two partitions")

    chem_chem, chem_bio, annotation = classify(edges)

    incident = (
        edges["node_a"].isin(held_out)
        | edges["node_b"].isin(held_out)
    )

    if condition == "strict":
        # v5 behaviour, applied in one pass: nothing incident to
        # a held-out drug, and no drug-to-biology annotation at
        # all, for any drug.
        remove = incident | annotation
    else:
        # Held-out drugs lose every link to biology but keep
        # their drug-drug context. Training annotations stay.
        remove = chem_bio & incident
        # Chemical-to-Disease and Chemical-to-Pathway families
        # are not annotation partners; drop them for held-out
        # drugs too, which the line above already covers.

    retained = edges.loc[~remove].copy()
    removed = edges.loc[remove].copy()

    # --- invariants -------------------------------------------
    r_chem_chem, r_chem_bio, r_annotation = classify(retained)

    held_out_bio = r_chem_bio & (
        retained["node_a"].isin(held_out)
        | retained["node_b"].isin(held_out)
    )
    if held_out_bio.any():
        raise AssertionError(
            f"{int(held_out_bio.sum())} retained edges link a "
            "held-out drug to a biological entity"
        )

    pairs = set(
        zip(retained["node_a"], retained["node_b"])
    ) | set(zip(retained["node_b"], retained["node_a"]))
    leaked = held_out_pairs & pairs
    if leaked:
        raise AssertionError(
            f"{len(leaked)} held-out labelled pairs are present "
            "as retained edges"
        )

    if condition == "strict":
        if r_annotation.any():
            raise AssertionError(
                "strict condition retained a drug-to-biology "
                "annotation edge"
            )
        if retained["node_a"].isin(held_out).any() or (
            retained["node_b"].isin(held_out).any()
        ):
            raise AssertionError(
                "strict condition retained an edge incident to "
                "a held-out drug"
            )
    else:
        training_annotation = r_annotation & (
            retained["node_a"].isin(training)
            | retained["node_b"].isin(training)
        )
        if not training_annotation.any():
            raise AssertionError(
                "connected condition retained no training "
                "annotation edges; check the master graph"
            )

    if len(retained) + len(removed) != len(edges):
        raise AssertionError("Edge accounting does not balance")

    # Both endpoints matter: a drug-drug edge can carry the
    # held-out drug on either side.
    drug_drug = retained.loc[r_chem_chem]
    with_context = set(drug_drug["node_a"]) | set(
        drug_drug["node_b"]
    )
    held_out_with_context = len(with_context & held_out)

    audit = {
        "condition": condition,
        "train_drugs": len(training),
        "held_out_drugs": len(held_out),
        "original_edges": len(edges),
        "retained_edges": len(retained),
        "removed_edges": len(removed),
        "retained_chemical_chemical": int(r_chem_chem.sum()),
        "retained_chemical_biology": int(r_chem_bio.sum()),
        "held_out_drugs_with_any_edge": held_out_with_context,
        "chemical_component_connected_to_biology": bool(
            r_chem_bio.any()
        ),
        "held_out_labelled_pairs_as_edges": 0,
        "removed_by_source": {
            str(k): int(v)
            for k, v in removed["source_database"]
            .value_counts()
            .items()
        },
    }
    return retained, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=["strict", "connected"],
        required=True,
    )
    parser.add_argument(
        "--graph",
        default=(
            "artifacts/graphs/"
            "clinpgx_string_reactome_ddi_v1"
        ),
    )
    parser.add_argument(
        "--splits", default="data/splits/v5_cold_drug_v1"
    )
    parser.add_argument(
        "--supervision",
        default="data/splits/v5_supervision_v1",
    )
    parser.add_argument(
        "--out", default=None,
        help="Default: artifacts/split_graphs/v6_<condition>",
    )
    args = parser.parse_args()

    graph_dir = Path(args.graph)
    splits_dir = Path(args.splits)
    supervision_dir = Path(args.supervision)
    out_dir = Path(
        args.out
        or f"artifacts/split_graphs/v6_{args.condition}"
    )

    if out_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite {out_dir}"
        )

    nodes, edges = load_graph(graph_dir)

    print("=" * 64)
    print(f"V6 SPLIT GRAPHS: {args.condition.upper()}")
    print("=" * 64)
    print(
        f"Master graph: {len(nodes)} nodes, "
        f"{len(edges)} edges\n"
    )

    out_dir.mkdir(parents=True)
    audits = []

    for seed in SEEDS:
        split = pd.read_csv(
            splits_dir / f"seed_{seed}.csv",
            dtype=str,
            keep_default_na=False,
        )
        if not split["node_key"].is_unique:
            raise ValueError(f"seed {seed}: duplicate drugs")

        held_out_pairs = load_supervision(
            supervision_dir, seed
        )

        retained, audit = build_seed(
            edges, split, args.condition, held_out_pairs
        )
        audit["seed"] = seed
        audit["held_out_labelled_pairs_checked"] = len(
            held_out_pairs
        )

        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir()
        retained.drop(
            columns=["node_a_type", "node_b_type"]
        ).to_csv(
            seed_dir / "training_message_passing_edges.csv",
            index=False,
        )
        (seed_dir / "audit.json").write_text(
            json.dumps(audit, indent=2) + "\n"
        )
        audits.append(audit)

        print(
            f"seed {seed:>3}  retained {audit['retained_edges']:>7}"
            f"  chem-bio {audit['retained_chemical_biology']:>6}"
            f"  held-out drugs with context "
            f"{audit['held_out_drugs_with_any_edge']:>4}"
        )

    summary = pd.DataFrame(audits)[
        [
            "seed",
            "condition",
            "retained_edges",
            "removed_edges",
            "retained_chemical_chemical",
            "retained_chemical_biology",
            "held_out_drugs_with_any_edge",
            "chemical_component_connected_to_biology",
        ]
    ]
    summary.to_csv(out_dir / "summary.csv", index=False)

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": f"v6_{args.condition}",
                "condition": args.condition,
                "master_graph": str(graph_dir),
                "splits": str(splits_dir),
                "seeds": list(SEEDS),
                "held_out_drug_biology_edges": 0,
                "note": (
                    "strict reproduces the v5 disconnected "
                    "chemical component; connected retains "
                    "training drug-to-biology annotations so "
                    "message passing can reach the gene side. "
                    "Neither condition is a proof that no "
                    "indirect path carries label information."
                ),
            },
            indent=2,
        )
        + "\n"
    )

    print("\n" + summary.to_string(index=False))
    print(f"\nWrote {out_dir}")

    connected = summary[
        "chemical_component_connected_to_biology"
    ].all()
    print(
        "\nChemical component reaches biology: "
        f"{'yes' if connected else 'no'}"
    )


if __name__ == "__main__":
    main()
