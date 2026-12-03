"""Gene-popularity baseline on BOTH partitions, with artifacts.

Version 1 of this script evaluated the validation partition only and
printed to stdout without writing anything, so its numbers never
reached the results chapter. The held-out test partition is the one
every model is reported on, so without a test popularity number there
is no way to say how much of a model's 0.34 test MRR is the drug and
how much is simply that some candidate genes are positive for many
drugs.

The baseline ignores the drug entirely. It ranks all 1,717 candidate
genes by how often each appears as a positive in the TRAINING split of
that seed, breaking ties by gene id, and scores every evaluation drug
against that one fixed ranking. Scoring matches the models exactly:
per-drug best-rank MRR and Hits@K over the raw, unfiltered ranking.

Any model that does not clearly beat this is not using the drug.

Usage
-----
    python scripts/baselines/gene_popularity_v2.py \
        --out artifacts/baselines/gene_popularity_v2
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/splits/v5_supervision_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
SEEDS = (17, 29, 43, 71, 101)
PARTITIONS = ("validation", "test")

# Gene nodes of the three Objective 4 audited pairs, read from
# O4_O4_Original_Phenotype_Evidence_Records.csv in the frozen set.
CASE_STUDIES = {
    "ketanserin - ABCB1": "Gene:PA267",
    "quinapril - ACE": "Gene:PA139",
    "iloperidone - EPM2A": "Gene:PA27832",
}


def evaluate(partition, seed, ranks, per_drug_rows):
    folder = ROOT / f"seed_{seed}"
    labels = pd.read_csv(
        folder / f"{partition}_positive.csv", dtype=str
    )
    split = pd.read_csv(SPLITS / f"seed_{seed}.csv", dtype=str)
    drugs = set(
        split.loc[split["split"] == partition, "node_key"]
    )

    grouped = {
        drug: set(genes)
        for drug, genes in labels.groupby("drug_node")["gene_node"]
    }
    missing = drugs - set(grouped)
    if missing:
        raise SystemExit(
            f"{partition} seed {seed}: {len(missing)} drugs without "
            "positive labels"
        )

    mrr, hits1, hits5, hits10, recall10 = [], [], [], [], []
    for drug in sorted(drugs):
        positives = grouped[drug]
        positive_ranks = [ranks[g] for g in positives]
        best = min(positive_ranks)
        mrr.append(1.0 / best)
        hits1.append(float(best <= 1))
        hits5.append(float(best <= 5))
        hits10.append(float(best <= 10))
        recall10.append(
            sum(r <= 10 for r in positive_ranks) / len(positives)
        )
        per_drug_rows.append({
            "partition": partition,
            "seed": seed,
            "drug_node": drug,
            "n_positives": len(positives),
            "best_rank": best,
            "MRR": 1.0 / best,
        })

    return {
        "partition": partition,
        "seed": seed,
        "drugs": len(drugs),
        "positives": len(labels),
        "MRR": float(np.mean(mrr)),
        "Hits@1": float(np.mean(hits1)),
        "Hits@5": float(np.mean(hits5)),
        "Hits@10": float(np.mean(hits10)),
        "Recall@10": float(np.mean(recall10)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="artifacts/baselines/gene_popularity_v2"
    )
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(
        ROOT / "candidate_genes.csv", dtype=str
    )["gene_node"].tolist()
    if len(candidates) != 1717 or len(set(candidates)) != 1717:
        raise SystemExit(
            f"expected 1717 unique candidate genes, got "
            f"{len(candidates)} ({len(set(candidates))} unique)"
        )

    rows, per_drug_rows, top_rows = [], [], []
    case_rows = []
    for seed in SEEDS:
        train = pd.read_csv(
            ROOT / f"seed_{seed}" / "train_positive.csv", dtype=str
        )
        counts = Counter(train["gene_node"])
        ranking = sorted(candidates, key=lambda g: (-counts[g], g))
        ranks = {gene: i + 1 for i, gene in enumerate(ranking)}

        for gene in ranking[:15]:
            top_rows.append({
                "seed": seed,
                "rank": ranks[gene],
                "gene_node": gene,
                "train_positive_drugs": counts[gene],
            })

        # Where the Objective 4 audited pairs sit in the prior. A case
        # whose gene the popularity baseline already returns for every
        # drug cannot be credited to drug-specific inference.
        for case, node in CASE_STUDIES.items():
            if node not in ranks:
                continue
            case_rows.append({
                "case": case,
                "gene_node": node,
                "seed": seed,
                "popularity_rank": ranks[node],
                "train_drugs": counts[node],
            })

        for partition in PARTITIONS:
            rows.append(
                evaluate(partition, seed, ranks, per_drug_rows)
            )

    frame = pd.DataFrame(rows)
    per_drug = pd.DataFrame(per_drug_rows)
    top = pd.DataFrame(top_rows)

    print("=" * 62)
    print("GENE-POPULARITY BASELINE, VERSION 2")
    print("Ranks candidate genes by training frequency alone.")
    print("The drug is never used.")
    print("=" * 62)

    print("\nPer seed:\n")
    print(frame.to_string(index=False, float_format="%.4f"))

    print("\nAcross five seeds:\n")
    summary_rows = []
    for partition in PARTITIONS:
        subset = frame[frame["partition"] == partition]
        if subset.empty:
            continue
        print(f"  {partition}:")
        record = {"partition": partition}
        for metric in (
            "MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10"
        ):
            mean = subset[metric].mean()
            sd = subset[metric].std(ddof=1)
            print(f"    {metric:<10} {mean:.4f} +/- {sd:.4f}")
            record[f"{metric}_mean"] = mean
            record[f"{metric}_sd"] = sd
        summary_rows.append(record)

    print("\nMost popular candidate genes, seed 17:\n")
    print(
        top[top["seed"] == 17][
            ["rank", "gene_node", "train_positive_drugs"]
        ].to_string(index=False)
    )

    frame.round(6).to_csv(
        out_dir / "per_seed_metrics.csv", index=False
    )
    pd.DataFrame(summary_rows).round(6).to_csv(
        out_dir / "summary_metrics.csv", index=False
    )
    per_drug.round(6).to_csv(
        out_dir / "per_drug_metrics.csv", index=False
    )
    top.to_csv(out_dir / "top_genes_by_seed.csv", index=False)

    if case_rows:
        cases = pd.DataFrame(case_rows)
        summary = cases.groupby(
            ["case", "gene_node"], as_index=False
        ).agg(
            popularity_rank=("popularity_rank", "mean"),
            rank_min=("popularity_rank", "min"),
            rank_max=("popularity_rank", "max"),
            train_drugs=("train_drugs", "mean"),
        ).sort_values("popularity_rank")
        summary["percentile"] = (
            100.0 * summary["popularity_rank"] / len(candidates)
        )
        print("\nObjective 4 case studies in the gene prior:\n")
        print(summary.to_string(index=False, float_format="%.1f"))
        cases.to_csv(
            out_dir / "case_study_ranks_per_seed.csv", index=False
        )
        summary.round(4).to_csv(
            out_dir / "case_study_ranks.csv", index=False
        )

    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
