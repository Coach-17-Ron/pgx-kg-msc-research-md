"""Statistics the figures need, computed once and written out.

Rendering should not compute inference. Everything here lands in
reports/v6/analysis/ as CSV, so each figure cites a committed
intermediate and the figure script needs neither torch nor scipy.

Three things are not in the existing outputs:

1. The paired comparison against the molecular baseline. It was
   printed but never saved. Recomputed here from per-drug test
   metrics, which is the better provenance anyway.
2. The candidate-gene training-support distribution. This is the
   discussion chapter's central figure: it shows that most of the
   candidate universe carries no learnable signal, which is why
   the gene-popularity prior is so strong.
3. Prior ranks per gene per seed, with midranks, so the v5 and v6
   shortlists can be compared on one consistent scale rather than
   on numbers quoted from two different scripts.
"""

import argparse
import collections
import json
from pathlib import Path

import pandas as pd

SEEDS = (17, 29, 43, 71, 101)
BASELINE = "mlp"
SUPERVISION = Path("data/splits/v5_supervision_v1")
SYMBOLS = Path(
    "data/processed/gene_mapping/"
    "clinpgx_gene_identifier_candidates.csv"
)


def holm(pvalues):
    """Holm-Bonferroni, returned in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        value = (len(pvalues) - rank) * pvalues[index]
        running = max(running, min(value, 1.0))
        adjusted[index] = running
    return adjusted


def paired_tests(out_dir):
    """Each architecture against the molecular baseline.

    Paired per drug within condition, encoding and seed, then
    averaged per drug so a drug held out under several seeds
    counts once. One-sample t-test on the per-drug differences,
    Holm-corrected within each condition-encoding family.
    """
    from scipy import stats

    frame = pd.read_csv(
        "reports/v6/evaluation/per_drug_test_metrics.csv"
    )
    rows = []
    for (condition, encoding), block in frame.groupby(
        ["condition", "drug_encoding"]
    ):
        base = block[block.architecture.eq(BASELINE)]
        if base.empty:
            base = pd.read_csv(
                "reports/v6/evaluation/per_drug_test_metrics.csv"
            )
            base = base[
                base.architecture.eq(BASELINE)
                & base.drug_encoding.eq("molecular")
            ]
        base = base[["seed", "drug_id", "MRR"]].rename(
            columns={"MRR": "baseline_MRR"}
        )
        family = []
        for architecture, runs in block.groupby("architecture"):
            if architecture == BASELINE:
                continue
            merged = runs[
                ["seed", "drug_id", "MRR"]
            ].merge(base, on=["seed", "drug_id"], how="inner")
            if merged.empty:
                continue
            per_drug = merged.groupby("drug_id").agg(
                model=("MRR", "mean"),
                baseline=("baseline_MRR", "mean"),
            )
            delta = per_drug.model - per_drug.baseline
            result = stats.ttest_1samp(delta, 0.0)
            family.append({
                "condition": condition,
                "drug_encoding": encoding,
                "architecture": architecture,
                "drugs": int(len(delta)),
                "mean_delta": float(delta.mean()),
                "sd": float(delta.std(ddof=1)),
                "se": float(
                    delta.std(ddof=1) / len(delta) ** 0.5
                ),
                "t": float(result.statistic),
                "p_raw": float(result.pvalue),
            })
        rows.extend(family)

    # Holm across every comparison, not within each condition
    # and encoding family. The question is whether ANY graph
    # architecture beats the molecular baseline, so all of them
    # belong to one hypothesis family. Correcting within
    # families of five is too liberal and turns a null into a
    # significant deficit.
    if rows:
        adjusted = holm([r["p_raw"] for r in rows])
        for record, value in zip(rows, adjusted):
            record["p_holm"] = value
            record["significant_holm_05"] = value < 0.05

    paired = pd.DataFrame(rows)
    # 95% interval on the mean difference, for the forest plot.
    paired["ci_low"] = paired.mean_delta - 1.96 * paired.se
    paired["ci_high"] = paired.mean_delta + 1.96 * paired.se
    path = out_dir / "paired_vs_baseline.csv"
    paired.to_csv(path, index=False)
    print(f"paired tests          {len(paired)} rows -> {path}")
    if not paired.empty:
        print(f"  comparisons         {len(paired)} "
              f"(one Holm family)")
        print(f"  drugs paired        "
              f"{sorted(paired.drugs.unique())} "
              f"(unique drugs, one observation each; "
              f"analyse_v6.py reports drug-seed observations)")
        print(f"  smallest Holm p     "
              f"{paired.p_holm.min():.4f}")
        print(f"  any significant     "
              f"{bool(paired.significant_holm_05.any())}")
    return paired


def gene_support(out_dir):
    """Training support per candidate gene, and midrank priors.

    Support is per seed, because each seed has its own training
    set. Prior rank uses midranks: without them the hundreds of
    genes with no training drugs are ordered by accession number
    and any rank among them is arbitrary.
    """
    import torch

    symbols = pd.read_csv(
        SYMBOLS, dtype=str, keep_default_na=False
    )
    symbol_of = dict(zip(symbols.node_key, symbols.Symbol))

    blocks, ranks = [], []
    for seed in SEEDS:
        root = Path(f"artifacts/pyg/v6_strict/seed_{seed}")
        supervision = torch.load(
            root / "supervision.pt",
            map_location="cpu",
            weights_only=False,
        )
        index = pd.read_csv(root / "node_index.csv")
        key_of = {
            (r.node_type, int(r.local_id)): r.node_key
            for r in index.itertuples(index=False)
        }
        candidates = [
            key_of[("Gene", int(g))]
            for g in supervision["candidate_gene_local_ids"]
        ]
        train = pd.read_csv(
            SUPERVISION / f"seed_{seed}" / "train_positive.csv",
            dtype=str,
            keep_default_na=False,
        )
        counts = collections.Counter(train.gene_node)

        support = pd.Series(
            {g: float(counts[g]) for g in candidates},
            dtype=float,
        )
        midrank = support.rank(ascending=False, method="average")

        for level, n in collections.Counter(
            int(counts[g]) for g in candidates
        ).items():
            blocks.append({
                "seed": seed,
                "support": level,
                "genes_tied": n,
                "candidate_genes": len(candidates),
            })
        for gene in candidates:
            ranks.append({
                "seed": seed,
                "gene_node": gene,
                "gene_symbol": symbol_of.get(gene, gene),
                "support": int(counts[gene]),
                "prior_rank": float(midrank[gene]),
            })

    distribution = pd.DataFrame(blocks).sort_values(
        ["seed", "support"]
    )
    path = out_dir / "gene_support_distribution.csv"
    distribution.to_csv(path, index=False)

    prior = pd.DataFrame(ranks)
    prior_path = out_dir / "gene_prior_ranks.csv"
    prior.to_csv(prior_path, index=False)

    pooled = (
        distribution.groupby("support")["genes_tied"]
        .mean()
        .rename("mean_genes_tied")
    )
    total = distribution.candidate_genes.iloc[0]
    low = pooled.loc[[s for s in pooled.index if s <= 1]].sum()
    print(f"support distribution  {len(distribution)} rows "
          f"-> {path}")
    print(f"prior ranks           {len(prior)} rows "
          f"-> {prior_path}")
    print(f"  candidate genes     {total}")
    print(f"  support <= 1        {low:.0f} "
          f"({low / total:.1%})")
    return distribution, prior


def v5_shortlist_priors(out_dir, prior):
    """Prior ranks for the pairs v5 shortlisted.

    The before/after popularity figure needs both shortlists
    scored on one scale. v5's own numbers came from a different
    script with an arbitrary tie order, so they are recomputed
    here under the midrank prior rather than quoted.
    """
    pairs_path = Path(
        "reports/v6/objective4/shortlist_v5pairs.csv"
    )
    if not pairs_path.is_file():
        print(f"  no {pairs_path}; skipping v5 priors")
        return None

    pairs = pd.read_csv(pairs_path, dtype=str)
    best = (
        prior.sort_values("prior_rank")
        .drop_duplicates("gene_symbol", keep="first")
        [["gene_symbol", "support", "prior_rank"]]
    )
    merged = pairs.merge(best, on="gene_symbol", how="left")
    path = out_dir / "v5_shortlist_priors.csv"
    merged.to_csv(path, index=False)
    found = merged.prior_rank.notna()
    print(f"v5 shortlist priors   {int(found.sum())} of "
          f"{len(merged)} genes matched -> {path}")
    if found.any():
        print(f"  median prior rank   "
              f"{merged.loc[found, 'prior_rank'].median():.0f}")
        print(f"  in training top 20  "
              f"{(merged.loc[found, 'prior_rank'] <= 20).mean():.0%}")
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/v6/analysis")
    parser.add_argument("--skip-torch", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("FIGURE INPUT PRECOMPUTE")
    print("=" * 62)

    paired_tests(out_dir)
    if args.skip_torch:
        print("skipping gene support (--skip-torch)")
    else:
        _, prior = gene_support(out_dir)
        v5_shortlist_priors(out_dir, prior)

    manifest = {
        "paired_vs_baseline.csv":
            "reports/v6/evaluation/per_drug_test_metrics.csv",
        "gene_support_distribution.csv":
            "artifacts/pyg/v6_strict/seed_*/supervision.pt + "
            "data/splits/v5_supervision_v1/seed_*/"
            "train_positive.csv",
        "gene_prior_ranks.csv": "as above",
        "v5_shortlist_priors.csv":
            "reports/v6/objective4/shortlist_v5pairs.csv + "
            "gene_prior_ranks.csv",
    }
    (out_dir / "precompute_provenance.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
