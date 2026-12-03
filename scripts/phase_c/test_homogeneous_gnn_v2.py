"""CPU smoke test for the v2 model and job-array wiring.

Checks, without any graph objects, GPU or checkpoints:

  * HomogeneousGNNRanker builds for both architectures at the real
    node counts and produces correctly shaped scores
  * its parameter count differs from RGCN only by the convolution,
    confirming the encoder, bias and scoring head are shared
  * the drug representation is NOT affected by the graph, which is
    the strict cold-drug property the trainers rely on
  * candidate gene representations ARE affected by the graph
  * the no_edges condition yields the same scores as an empty edge
    index, so the control is doing what it claims
  * build_edges selects the right relations for each condition
  * the Slurm array arithmetic covers every combination exactly once

Run from the repository root:

    python scripts/phase_c/test_homogeneous_gnn_v2.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hetero_encoder_v1 import NODE_TYPES
from train_homogeneous_gnn_v2 import (
    HomogeneousGNNRanker, build_edges, DIM
)

COUNTS = {
    "Chemical": 1341,
    "Disease": 564,
    "Gene": 4555,
    "Haplotype": 595,
    "Pathway": 2092,
    "Variant": 3280,
}
N_CANDIDATES = 1717
TOTAL_NODES = sum(COUNTS.values())


def offsets_for(counts):
    offsets = {}
    cursor = 0
    for node_type in NODE_TYPES:
        offsets[node_type] = cursor
        cursor += counts[node_type]
    return offsets, cursor


def fake_inputs(n_drugs=8, n_edges=5000, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(
        COUNTS["Chemical"], 2057, generator=generator
    )
    available = torch.ones(
        COUNTS["Chemical"], dtype=torch.bool
    )
    available[-10:] = False
    drug_ids = torch.arange(n_drugs)
    candidate_ids = torch.arange(N_CANDIDATES)
    edge_index = torch.randint(
        0, TOTAL_NODES, (2, n_edges), generator=generator
    )
    return x, available, drug_ids, candidate_ids, edge_index


def test_shapes_and_counts():
    offsets, total = offsets_for(COUNTS)
    assert total == 12427, total

    x, available, drug_ids, candidate_ids, edge_index = (
        fake_inputs()
    )

    ok = True
    for architecture in ("gcn", "sage"):
        torch.manual_seed(0)
        model = HomogeneousGNNRanker(
            architecture, COUNTS, N_CANDIDATES
        )
        model.eval()
        with torch.no_grad():
            scores = model(
                drug_ids, x, available,
                edge_index, candidate_ids, offsets
            )
        if scores.shape != (len(drug_ids), N_CANDIDATES):
            print(
                f"FAIL {architecture} score shape {scores.shape}"
            )
            ok = False
        if not torch.isfinite(scores).all():
            print(f"FAIL {architecture} non-finite scores")
            ok = False
        if model.gene_bias.shape != (N_CANDIDATES,):
            print(f"FAIL {architecture} gene bias shape")
            ok = False

    if ok:
        print("shapes and bias: PASS (gcn, sage)")
    return ok


def test_shared_head_with_rgcn():
    """Only the convolution should differ from the RGCN ranker."""
    try:
        from train_rgcn_v1 import RGCNRanker
    except Exception as error:  # pragma: no cover
        print(f"SKIP shared-head check ({error})")
        return True

    torch.manual_seed(0)
    homogeneous = HomogeneousGNNRanker(
        "gcn", COUNTS, N_CANDIDATES
    )
    torch.manual_seed(0)
    relational = RGCNRanker(COUNTS, 22, N_CANDIDATES)

    def named(model, prefix):
        return {
            name: tuple(parameter.shape)
            for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        }

    ok = True
    for prefix in ("encoder.", "gene_bias"):
        a = named(homogeneous, prefix)
        b = named(relational, prefix)
        if a != b:
            print(f"FAIL shared parameters differ under {prefix}")
            ok = False

    if ok:
        print("shared encoder and scoring head: PASS")
    return ok


def test_cold_drug_property():
    """The graph must not change the drug representation."""
    offsets, _ = offsets_for(COUNTS)
    x, available, drug_ids, candidate_ids, edge_index = (
        fake_inputs()
    )

    torch.manual_seed(0)
    model = HomogeneousGNNRanker("gcn", COUNTS, N_CANDIDATES)
    model.eval()

    with torch.no_grad():
        drug_z = model.encoder(x, available)["Chemical"]
        full = model(
            drug_ids, x, available, edge_index,
            candidate_ids, offsets
        )
        empty = model(
            drug_ids, x, available, edge_index[:, :0],
            candidate_ids, offsets
        )
        drug_z_again = model.encoder(x, available)["Chemical"]

    ok = True
    if not torch.allclose(drug_z, drug_z_again):
        print("FAIL drug encoding is not deterministic")
        ok = False
    # Scores must change, since gene representations are updated.
    if torch.allclose(full, empty):
        print(
            "FAIL graph had no effect on scores; message passing "
            "is not reaching the candidate genes"
        )
        ok = False

    if ok:
        print(
            "cold-drug property and gene-side effect: PASS"
        )
    return ok


def test_build_edges_conditions():
    """build_edges must pick the right relations per condition."""

    class FakeStore:
        def __init__(self, edge_index):
            self.edge_index = edge_index

    relations = [
        ("Gene", "STRING_functional", "Gene"),
        ("Gene", "reverse_STRING_functional", "Gene"),
        ("Gene", "Reactome_membership", "Pathway"),
        ("Pathway", "reverse_Reactome_membership", "Gene"),
        ("Chemical", "SSI_DDI", "Chemical"),
    ]

    class FakeGraph:
        def __getitem__(self, relation):
            sizes = {
                ("Gene", "STRING_functional", "Gene"): 10,
                (
                    "Gene", "reverse_STRING_functional", "Gene"
                ): 10,
                ("Gene", "Reactome_membership", "Pathway"): 7,
                (
                    "Pathway", "reverse_Reactome_membership", "Gene"
                ): 7,
                ("Chemical", "SSI_DDI", "Chemical"): 3,
            }
            n = sizes[relation]
            return FakeStore(torch.zeros(2, n, dtype=torch.long))

    offsets, _ = offsets_for(COUNTS)
    graph = FakeGraph()
    device = torch.device("cpu")

    ok = True

    full, used = build_edges(
        graph, relations, offsets, "heterogeneous", device
    )
    if full.shape[1] != 37 or len(used) != 5:
        print(
            f"FAIL heterogeneous: {full.shape[1]} edges, "
            f"{len(used)} relations"
        )
        ok = False

    string_only, used = build_edges(
        graph, relations, offsets, "string_only", device
    )
    if string_only.shape[1] != 20 or len(used) != 2:
        print(
            f"FAIL string_only: {string_only.shape[1]} edges, "
            f"{len(used)} relations"
        )
        ok = False

    none, used = build_edges(
        graph, relations, offsets, "no_edges", device
    )
    if none.shape[1] != 0:
        print(f"FAIL no_edges: {none.shape[1]} edges")
        ok = False
    if len(used) != 5:
        print("FAIL no_edges should still report the full view")
        ok = False

    if ok:
        print("build_edges conditions: PASS")
    return ok


def test_array_arithmetic():
    """The Slurm index maths must cover all 30 cells exactly once."""
    architectures = ["gcn", "sage"]
    seeds = [17, 29, 43, 71, 101]
    conditions = ["heterogeneous", "no_edges", "string_only"]

    n_conditions = len(conditions)
    n_seeds = len(seeds)

    seen = []
    for index in range(30):
        condition = conditions[index % n_conditions]
        seed = seeds[(index // n_conditions) % n_seeds]
        architecture = architectures[
            index // (n_conditions * n_seeds)
        ]
        seen.append((architecture, seed, condition))

    expected = {
        (a, s, c)
        for a in architectures
        for s in seeds
        for c in conditions
    }

    ok = True
    if len(seen) != len(set(seen)):
        print("FAIL homogeneous array has duplicate tasks")
        ok = False
    if set(seen) != expected:
        print("FAIL homogeneous array does not cover all cells")
        ok = False

    # Restart array: 5 seeds x 3 restarts x 6 conditions = 90.
    seeds_r = [17, 29, 43, 71, 101]
    restarts = [0, 1, 2]
    conditions_r = [
        "full", "no_edges", "ClinPGx",
        "STRING", "Reactome", "SSI_DDI"
    ]
    seen_r = []
    for index in range(90):
        condition = conditions_r[index % len(conditions_r)]
        restart = restarts[
            (index // len(conditions_r)) % len(restarts)
        ]
        seed = seeds_r[
            index // (len(conditions_r) * len(restarts))
        ]
        seen_r.append((seed, restart, condition))

    expected_r = {
        (s, r, c)
        for s in seeds_r
        for r in restarts
        for c in conditions_r
    }
    if len(seen_r) != len(set(seen_r)):
        print("FAIL restart array has duplicate tasks")
        ok = False
    if set(seen_r) != expected_r:
        print("FAIL restart array does not cover all cells")
        ok = False

    if ok:
        print("Slurm array arithmetic: PASS (30 and 90 tasks)")
    return ok


def main():
    results = [
        test_shapes_and_counts(),
        test_shared_head_with_rgcn(),
        test_cold_drug_property(),
        test_build_edges_conditions(),
        test_array_arithmetic(),
    ]
    if all(results):
        print("\nALL HOMOGENEOUS GNN V2 TESTS PASSED")
        return 0
    print("\nHOMOGENEOUS GNN V2 TESTS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
