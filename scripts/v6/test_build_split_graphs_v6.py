"""Tests for build_split_graphs_v6.py.

Runs on a small synthetic graph, so it needs none of the
gitignored source data and can be run anywhere.

Covers:
  1. strict reproduces the v5 outcome: the chemical component is
     disconnected and nothing incident to a held-out drug remains
  2. connected keeps training annotations, gives held-out drugs
     drug-drug context only, and never links them to biology
  3. the held-out label leakage assertion actually fires
  4. edge accounting balances under both conditions

Usage
-----
    python scripts/v6/test_build_split_graphs_v6.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_split_graphs_v6 import (  # noqa: E402
    build_seed,
    classify,
)

NODES = [
    ("Chemical:C1", "Chemical"),
    ("Chemical:C2", "Chemical"),
    ("Chemical:C3", "Chemical"),
    ("Chemical:C4", "Chemical"),
    ("Chemical:C5", "Chemical"),
    ("Gene:G1", "Gene"),
    ("Gene:G2", "Gene"),
    ("Gene:G3", "Gene"),
    ("Variant:V1", "Variant"),
    ("Haplotype:H1", "Haplotype"),
    ("Pathway:P1", "Pathway"),
    ("Disease:D1", "Disease"),
]

EDGES = [
    # drug-drug context, training and held-out
    ("e1", "Chemical:C1", "Chemical:C2", "SSI-DDI"),
    ("e2", "Chemical:C1", "Chemical:C4", "SSI-DDI"),
    ("e3", "Chemical:C3", "Chemical:C5", "SSI-DDI"),
    ("e4", "Chemical:C2", "Chemical:C3", "ClinPGx"),
    # training drug annotations
    ("e5", "Chemical:C1", "Gene:G1", "ClinPGx"),
    ("e6", "Chemical:C2", "Gene:G2", "ClinPGx"),
    ("e7", "Chemical:C3", "Variant:V1", "ClinPGx"),
    ("e8", "Chemical:C1", "Haplotype:H1", "ClinPGx"),
    # held-out drug annotations, must never survive
    ("e9", "Chemical:C4", "Gene:G2", "ClinPGx"),
    ("e10", "Chemical:C5", "Gene:G3", "ClinPGx"),
    ("e11", "Chemical:C4", "Variant:V1", "ClinPGx"),
    # biology-only context
    ("e12", "Gene:G1", "Gene:G2", "STRING"),
    ("e13", "Gene:G2", "Pathway:P1", "Reactome"),
    ("e14", "Gene:G3", "Disease:D1", "ClinPGx"),
    ("e15", "Variant:V1", "Gene:G1", "ClinPGx"),
]

SPLIT = [
    ("Chemical:C1", "train"),
    ("Chemical:C2", "train"),
    ("Chemical:C3", "train"),
    ("Chemical:C4", "validation"),
    ("Chemical:C5", "test"),
]

HELD_OUT_PAIRS = {
    ("Chemical:C4", "Gene:G2"),
    ("Chemical:C5", "Gene:G3"),
}

HELD_OUT = {"Chemical:C4", "Chemical:C5"}


def fixture():
    nodes = pd.DataFrame(
        NODES, columns=["node_key", "node_type"]
    )
    edges = pd.DataFrame(
        EDGES,
        columns=[
            "edge_id", "node_a", "node_b", "source_database"
        ],
    )
    node_type = dict(
        zip(nodes["node_key"], nodes["node_type"])
    )
    edges = edges.assign(
        node_a_type=edges["node_a"].map(node_type),
        node_b_type=edges["node_b"].map(node_type),
    )
    split = pd.DataFrame(
        SPLIT, columns=["node_key", "split"]
    )
    return edges, split


def incident_to_held_out(frame):
    return (
        frame["node_a"].isin(HELD_OUT)
        | frame["node_b"].isin(HELD_OUT)
    )


def test_strict():
    edges, split = fixture()
    retained, audit = build_seed(
        edges, split, "strict", HELD_OUT_PAIRS
    )

    _, chem_bio, annotation = classify(retained)

    assert not chem_bio.any(), (
        "strict must leave no chemical-to-biology edge"
    )
    assert not annotation.any()
    assert not incident_to_held_out(retained).any(), (
        "strict must drop every held-out incident edge"
    )
    assert audit[
        "chemical_component_connected_to_biology"
    ] is False
    assert audit["held_out_drugs_with_any_edge"] == 0

    # Training drug-drug and biology-only context survive.
    assert "e1" in set(retained["edge_id"])
    assert "e12" in set(retained["edge_id"])
    assert audit["retained_edges"] + audit["removed_edges"] == (
        len(edges)
    )
    print("strict condition: PASS")


def test_connected():
    edges, split = fixture()
    retained, audit = build_seed(
        edges, split, "connected", HELD_OUT_PAIRS
    )

    kept = set(retained["edge_id"])

    # Training annotations of all three partner types survive.
    for edge_id in ("e5", "e6", "e7", "e8"):
        assert edge_id in kept, (
            f"{edge_id} is a training annotation and must "
            "survive the connected condition"
        )

    # Held-out annotations never survive.
    for edge_id in ("e9", "e10", "e11"):
        assert edge_id not in kept, (
            f"{edge_id} links a held-out drug to biology"
        )

    # Held-out drugs keep drug-drug context only.
    for edge_id in ("e2", "e3"):
        assert edge_id in kept

    held_out_edges = retained.loc[
        incident_to_held_out(retained)
    ]
    _, held_out_bio, _ = classify(held_out_edges)
    assert not held_out_bio.any()

    assert audit[
        "chemical_component_connected_to_biology"
    ] is True
    assert audit["held_out_drugs_with_any_edge"] == 2
    assert audit["retained_edges"] + audit["removed_edges"] == (
        len(edges)
    )
    print("connected condition: PASS")


def test_leakage_assertion_fires():
    edges, split = fixture()

    # A held-out labelled pair smuggled in as a non-annotation
    # edge: the family filter would miss it, the pair check
    # must not.
    smuggled = pd.DataFrame(
        [{
            "edge_id": "e99",
            "node_a": "Chemical:C4",
            "node_b": "Gene:G2",
            "source_database": "SSI-DDI",
            "node_a_type": "Chemical",
            "node_b_type": "Gene",
        }]
    )
    polluted = pd.concat([edges, smuggled], ignore_index=True)

    # Rebuild with the pair filter disabled for the family rule
    # by claiming the edge is already held-out free.
    try:
        build_seed(polluted, split, "connected", set())
    except AssertionError:
        raise SystemExit(
            "family filter should still remove this edge"
        )

    # With the pair set supplied, a retained copy must raise.
    # Force retention by marking both endpoints as chemicals so
    # the chem-bio rule does not catch it.
    disguised = polluted.copy()
    disguised.loc[
        disguised["edge_id"].eq("e99"), "node_b_type"
    ] = "Chemical"

    try:
        build_seed(
            disguised, split, "connected", HELD_OUT_PAIRS
        )
    except AssertionError as exc:
        assert "held-out labelled pairs" in str(exc)
        print("leakage assertion: PASS")
        return

    raise SystemExit(
        "leakage assertion did not fire on a retained "
        "held-out labelled pair"
    )


def main():
    test_strict()
    test_connected()
    test_leakage_assertion_fires()
    print("\nALL SPLIT GRAPH V6 TESTS PASSED")


if __name__ == "__main__":
    main()
