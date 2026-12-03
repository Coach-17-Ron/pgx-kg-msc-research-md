"""Prove ranking_v2 reproduces ranking_v1 exactly, then check the
new metric definitions and the filtered protocol on hand-worked
cases.

Run from the repository root:

    python scripts/phase_c/test_ranking_v2.py

Requires no GPU and no graph objects. Exits non-zero on any failure.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ranking_v1 import (
    evaluate_candidate_ranking as evaluate_v1,
)
from ranking_v2 import (
    evaluate_candidate_ranking as evaluate_v2,
)

V1_KEYS = (
    "MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10",
    "evaluated_drugs", "total_drugs", "positive_pairs",
)


def random_case(seed, n_drugs=40, n_genes=300, n_positives=90,
                tied=False):
    generator = torch.Generator().manual_seed(seed)

    drug_ids = torch.arange(n_drugs)
    candidate_gene_ids = torch.arange(1000, 1000 + n_genes)

    if tied:
        # Heavy ties, to exercise deterministic tie-breaking.
        scores = torch.randint(
            0, 3, (n_drugs, n_genes),
            generator=generator
        ).float()
    else:
        scores = torch.randn(
            n_drugs, n_genes, generator=generator
        )

    drugs = torch.randint(
        0, n_drugs, (n_positives,), generator=generator
    )
    genes = candidate_gene_ids[torch.randint(
        0, n_genes, (n_positives,), generator=generator
    )]

    pairs = set(zip(drugs.tolist(), genes.tolist()))
    pairs = sorted(pairs)
    positive_pairs = torch.tensor(pairs).T.contiguous()

    return drug_ids, candidate_gene_ids, scores, positive_pairs


def test_v1_equivalence():
    failures = 0
    for seed in range(1, 26):
        for tied in (False, True):
            case = random_case(seed, tied=tied)

            summary_v1, rows_v1 = evaluate_v1(*case)
            summary_v2, rows_v2 = evaluate_v2(*case)

            for key in V1_KEYS:
                a = summary_v1[key]
                b = summary_v2[key]
                if isinstance(a, float):
                    same = abs(a - b) < 1e-12
                else:
                    same = a == b
                if not same:
                    print(
                        f"FAIL seed={seed} tied={tied} "
                        f"{key}: v1={a} v2={b}"
                    )
                    failures += 1

            if len(rows_v1) != len(rows_v2):
                print(
                    f"FAIL seed={seed} tied={tied} "
                    f"row count {len(rows_v1)} vs {len(rows_v2)}"
                )
                failures += 1
                continue

            for r1, r2 in zip(rows_v1, rows_v2):
                if r1["drug_id"] != r2["drug_id"]:
                    print(f"FAIL seed={seed} drug order differs")
                    failures += 1
                for key in (
                    "n_positives", "MRR", "Hits@1",
                    "Hits@5", "Hits@10", "Recall@10",
                ):
                    if abs(r1[key] - r2[key]) > 1e-12:
                        print(
                            f"FAIL seed={seed} drug "
                            f"{r1['drug_id']} {key}: "
                            f"{r1[key]} vs {r2[key]}"
                        )
                        failures += 1

    if failures:
        print(f"\nv1 equivalence: {failures} FAILURES")
        return False

    print("v1 equivalence: PASS (50 cases, aggregates and rows)")
    return True


def test_per_pair_definitions():
    """Hand-worked case.

    One drug, five candidate genes, scores descending by column.
    Positives sit at ranks 1 and 4.

    best-rank  MRR  = 1/1 = 1.0
    best-rank  H@1  = 1.0
    per-pair   MRR  = (1/1 + 1/4) / 2 = 0.625
    per-pair   H@1  = 1/2 = 0.5
    Recall@10       = 2/2 = 1.0
    """
    drug_ids = torch.tensor([0])
    candidate_gene_ids = torch.tensor([10, 11, 12, 13, 14])
    scores = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    positive_pairs = torch.tensor([[0, 0], [10, 13]])

    summary, _, per_pair = evaluate_v2(
        drug_ids, candidate_gene_ids, scores, positive_pairs,
        return_rows=True
    )

    checks = {
        "MRR": 1.0,
        "Hits@1": 1.0,
        "Recall@10": 1.0,
        "pair_MRR_micro": 0.625,
        "pair_Hits@1_micro": 0.5,
        "pair_Hits@5_micro": 1.0,
        "pair_MRR_macro": 0.625,
    }

    ok = True
    for key, expected in checks.items():
        if abs(summary[key] - expected) > 1e-12:
            print(
                f"FAIL per-pair {key}: "
                f"got {summary[key]}, expected {expected}"
            )
            ok = False

    ranks = sorted(row["rank"] for row in per_pair)
    if ranks != [1, 4]:
        print(f"FAIL per-pair ranks: {ranks}, expected [1, 4]")
        ok = False

    if ok:
        print("per-pair definitions: PASS")
    return ok


def test_filtered_protocol():
    """Same case, filtered ranking.

    The positive at raw rank 4 has one other positive above it, so
    its filtered rank is 3. The best positive is unaffected.

    per-pair filtered MRR = (1/1 + 1/3) / 2 = 0.666...
    """
    drug_ids = torch.tensor([0])
    candidate_gene_ids = torch.tensor([10, 11, 12, 13, 14])
    scores = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    positive_pairs = torch.tensor([[0, 0], [10, 13]])

    summary, _, per_pair = evaluate_v2(
        drug_ids, candidate_gene_ids, scores, positive_pairs,
        filtered=True, return_rows=True
    )

    ok = True

    ranks = sorted(row["rank"] for row in per_pair)
    if ranks != [1, 3]:
        print(f"FAIL filtered ranks: {ranks}, expected [1, 3]")
        ok = False

    expected = (1.0 + 1.0 / 3.0) / 2.0
    if abs(summary["pair_MRR_micro"] - expected) > 1e-12:
        print(
            f"FAIL filtered pair MRR: "
            f"{summary['pair_MRR_micro']} vs {expected}"
        )
        ok = False

    if summary["ranking_protocol"] != "filtered":
        print("FAIL filtered protocol not recorded")
        ok = False

    # Filtered ranks can never exceed raw ranks.
    for row in per_pair:
        if row["filtered_rank"] > row["raw_rank"]:
            print("FAIL filtered rank above raw rank")
            ok = False

    if ok:
        print("filtered protocol: PASS")
    return ok


def test_filtered_never_worse():
    """Over random cases, filtered MRR >= raw MRR, always."""
    ok = True
    for seed in range(1, 16):
        case = random_case(seed)
        raw, _ = evaluate_v2(*case, filtered=False)
        flt, _ = evaluate_v2(*case, filtered=True)
        if flt["MRR"] + 1e-12 < raw["MRR"]:
            print(
                f"FAIL seed={seed} filtered MRR "
                f"{flt['MRR']} below raw {raw['MRR']}"
            )
            ok = False
    if ok:
        print("filtered monotonicity: PASS (15 cases)")
    return ok


def main():
    results = [
        test_v1_equivalence(),
        test_per_pair_definitions(),
        test_filtered_protocol(),
        test_filtered_never_worse(),
    ]
    if all(results):
        print("\nALL RANKING V2 TESTS PASSED")
        return 0
    print("\nRANKING V2 TESTS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
