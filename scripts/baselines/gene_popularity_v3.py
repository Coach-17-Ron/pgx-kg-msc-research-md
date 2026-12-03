"""Gene-popularity baseline, with gene symbols resolved.

Version 2 produced correct numbers but reported bare ClinPGx
accessions, which cannot go into a thesis table. The accession to
symbol mapping already exists in the repository, in the ClinPGx source
audit, so it is read from there rather than downloaded.

The baseline itself is unchanged. It ranks all candidate genes by the
number of training drugs for which they are positive, ignores the drug
entirely, and scores every evaluation drug against that one fixed
ranking. Scoring matches the models exactly, namely per-drug best-rank
MRR and Hits@K over the raw unfiltered ranking.

Usage
-----
    python scripts/baselines/gene_popularity_v3.py \
        --out artifacts/baselines/gene_popularity_v3
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/splits/v5_supervision_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
AUDIT = Path("reports/clinpgx_source_audit/drug_gene_evidence_records.csv")
SEEDS = (17, 29, 43, 71, 101)
PARTITIONS = ("validation", "test")

CASE_STUDIES = {
    "ketanserin - ABCB1": "Gene:PA267",
    "quinapril - ACE": "Gene:PA139",
    "iloperidone - EPM2A": "Gene:PA27832",
}


def load_symbols():
    """Accession to gene symbol, from the ClinPGx source audit."""
    if not AUDIT.is_file():
        print(f"  note: {AUDIT} absent, symbols will be blank")
        return {}
    frame = pd.read_csv(AUDIT, dtype=str, low_memory=False)
    found = []
    for i in (1, 2):
        cols = [f"Entity{i}_id", f"Entity{i}_name", f"Entity{i}_type"]
        if not all(c in frame.columns for c in cols):
            continue
        sub = frame[cols].dropna()
        sub.columns = ["id", "symbol", "type"]
        found.append(
            sub[sub["type"].str.lower().str.contains("gene", na=False)]
        )
    if not found:
        return {}
    merged = pd.concat(found).drop_duplicates("id")
    return dict(zip(merged["id"], merged["symbol"]))


def symbol_for(node, symbols):
    """Candidate nodes are prefixed Gene:PAxxxx; the audit is not."""
    return symbols.get(node.split(":", 1)[-1], "")


def evaluate(partition, seed, ranks, per_drug_rows):
    folder = ROOT / f"seed_{seed}"
    labels = pd.read_csv(folder / f"{partition}_positive.csv", dtype=str)
    split = pd.read_csv(SPLITS / f"seed_{seed}.csv", dtype=str)
    drugs = set(split.loc[split["split"] == partition, "node_key"])

    grouped = {
        drug: set(genes)
        for drug, genes in labels.groupby("drug_node")["gene_node"]
    }
    missing = drugs - set(grouped)
    if missing:
        raise SystemExit(
            f"{partition} seed {seed}: {len(missing)} drugs without labels"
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
            "partition": partition, "seed": seed, "drug_node": drug,
            "n_positives": len(positives), "best_rank": best,
            "MRR": 1.0 / best,
        })

    return {
        "partition": partition, "seed": seed, "drugs": len(drugs),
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
        "--out", default="artifacts/baselines/gene_popularity_v3"
    )
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    symbols = load_symbols()
    print(f"resolved {len(symbols)} gene symbols from the source audit\n")

    candidates = pd.read_csv(
        ROOT / "candidate_genes.csv", dtype=str
    )["gene_node"].tolist()
    if len(candidates) != len(set(candidates)):
        raise SystemExit("candidate gene list contains duplicates")

    rows, per_drug_rows, top_rows, case_rows = [], [], [], []
    for seed in SEEDS:
        train = pd.read_csv(
            ROOT / f"seed_{seed}" / "train_positive.csv", dtype=str
        )
        counts = Counter(train["gene_node"])
        ranking = sorted(candidates, key=lambda g: (-counts[g], g))
        ranks = {gene: i + 1 for i, gene in enumerate(ranking)}

        for gene in ranking[: args.top]:
            top_rows.append({
                "seed": seed, "rank": ranks[gene], "gene_node": gene,
                "gene_symbol": symbol_for(gene, symbols),
                "train_positive_drugs": counts[gene],
            })

        for case, node in CASE_STUDIES.items():
            if node in ranks:
                case_rows.append({
                    "case": case, "gene_node": node,
                    "gene_symbol": symbol_for(node, symbols),
                    "seed": seed, "popularity_rank": ranks[node],
                    "train_drugs": counts[node],
                })

        for partition in PARTITIONS:
            rows.append(evaluate(partition, seed, ranks, per_drug_rows))

    frame = pd.DataFrame(rows)
    print("=" * 66)
    print("GENE-POPULARITY BASELINE, VERSION 3")
    print("Ranks candidate genes by training frequency. The drug is "
          "never used.")
    print("=" * 66)
    print("\nAcross five seeds:\n")

    summary_rows = []
    for partition in PARTITIONS:
        subset = frame[frame["partition"] == partition]
        print(f"  {partition}:")
        record = {"partition": partition}
        for metric in ("MRR", "Hits@1", "Hits@5", "Hits@10", "Recall@10"):
            mean, sd = subset[metric].mean(), subset[metric].std(ddof=1)
            print(f"    {metric:<10} {mean:.4f} +/- {sd:.4f}")
            record[f"{metric}_mean"] = mean
            record[f"{metric}_sd"] = sd
        summary_rows.append(record)

    # Stability of the ordering matters more than the mean rank, since a
    # gene ranked first in every split is not an averaging artefact.
    top = pd.DataFrame(top_rows)
    consensus = (
        top.groupby(["gene_node", "gene_symbol"], as_index=False)
        .agg(mean_rank=("rank", "mean"), rank_min=("rank", "min"),
             rank_max=("rank", "max"),
             mean_train_drugs=("train_positive_drugs", "mean"),
             seeds_in_top=("seed", "nunique"))
        .sort_values("mean_rank")
    )
    print(f"\nMost popular candidate genes, consensus across five "
          f"splits (top {args.top}):\n")
    print(consensus.head(args.top).to_string(
        index=False, float_format="%.1f"))

    cases = pd.DataFrame(case_rows)
    if not cases.empty:
        case_summary = (
            cases.groupby(["case", "gene_node", "gene_symbol"],
                          as_index=False)
            .agg(popularity_rank=("popularity_rank", "mean"),
                 rank_min=("popularity_rank", "min"),
                 rank_max=("popularity_rank", "max"),
                 train_drugs=("train_drugs", "mean"))
            .sort_values("popularity_rank")
        )
        case_summary["percentile"] = (
            100.0 * case_summary["popularity_rank"] / len(candidates)
        )
        case_summary["rank_1_in_all_splits"] = (
            (case_summary["rank_min"] == 1) & (case_summary["rank_max"] == 1)
        )
        print("\nObjective 4 case studies in the gene prior:\n")
        print(case_summary.to_string(index=False, float_format="%.1f"))
        case_summary.round(4).to_csv(
            out_dir / "case_study_ranks.csv", index=False)
        cases.to_csv(
            out_dir / "case_study_ranks_per_seed.csv", index=False)

    frame.round(6).to_csv(out_dir / "per_seed_metrics.csv", index=False)
    pd.DataFrame(summary_rows).round(6).to_csv(
        out_dir / "summary_metrics.csv", index=False)
    pd.DataFrame(per_drug_rows).round(6).to_csv(
        out_dir / "per_drug_metrics.csv", index=False)
    top.to_csv(out_dir / "top_genes_by_seed.csv", index=False)
    consensus.round(4).to_csv(
        out_dir / "top_genes_consensus.csv", index=False)
    pd.DataFrame(
        sorted(symbols.items()), columns=["gene_node_id", "gene_symbol"]
    ).to_csv(out_dir / "gene_accession_to_symbol.csv", index=False)

    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
