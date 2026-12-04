"""Objective 4 screening ledger.

Joins the model's evidence for each nomination to what the
literature search returned, and classifies the relationship so
that positive controls are not counted as hypotheses.

Why the classification matters
------------------------------
A model that ranks KIT first for nilotinib has recovered
nilotinib's own target. That is a validity check -- it shows the
pipeline is not emitting noise -- but it is not a
pharmacogenomic hypothesis, and reporting it as one would
overstate the result. Four classes:

  target_or_family  the drug's molecular target, or a close
                    paralogue or family member of it
  adme              an enzyme or transporter acting on the drug
  candidate_pgx     a plausible variant-response hypothesis that
                    is neither the target nor established ADME
  unsupported       no mechanistic rationale found

Evidence tiers
--------------
Records are sorted by publication date, not relevance, so a
sample is reproducible. Pairs with ten or fewer records are
screened in full. Above that, the record count already
establishes that the co-mention is well documented, and a fixed
sample of the ten oldest is screened to confirm the co-mention
is substantive rather than incidental. The tier is recorded per
pair so no claim rests on an unstated sampling rule.

No post-snapshot validation
---------------------------
One record across all thirty pairs postdates the ClinPGx
snapshot. This design cannot show prediction of future
knowledge; it can show recovery of documented relationships
that the curated set omits. The ledger is written to support
that claim and not a stronger one.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

RELATIONSHIP = {
    ("nilotinib", "KIT"): "target_or_family",
    ("nilotinib", "EGFR"): "target_or_family",
    ("enasidenib", "IDH1"): "target_or_family",
    ("enasidenib", "EGFR"): "unsupported",
    ("vandetanib", "ERBB2"): "target_or_family",
    ("aceclofenac", "PTGS2"): "target_or_family",
    ("aceclofenac", "LTA"): "unsupported",
    ("mianserin", "DRD2"): "target_or_family",
    ("mianserin", "SLC6A4"): "target_or_family",
    ("isoproterenol", "CACNA1C"): "candidate_pgx",
    ("isoproterenol", "GRK5"): "candidate_pgx",
    ("nitroglycerin", "CACNA1C"): "candidate_pgx",
    ("labetalol", "ACE"): "candidate_pgx",
    ("ticagrelor", "ESR2"): "unsupported",
    ("valdecoxib", "CYP2C9"): "adme",
    ("nalidixic acid", "CYP2C9"): "adme",
    ("trimethadione", "CYP2E1"): "adme",
    ("cidofovir", "CYP2E1"): "unsupported",
    ("neratinib", "UGT1A1"): "adme",
    ("ABT-751", "UGT1A1"): "adme",
    ("cladribine", "NT5C2"): "candidate_pgx",
    ("cidofovir", "ABCC4"): "adme",
    ("trastuzumab deruxtecan", "ABCG2"): "adme",
    ("calcein", "SLCO1B1"): "adme",
    ("vecuronium", "BCHE"): "unsupported",
    ("2-oxo-clopidogrel", "PEAR1"): "candidate_pgx",
    ("hydroxybupropion", "DRD2"): "candidate_pgx",
    ("hydroxybupropion", "ADRA2A"): "candidate_pgx",
    ("mesalazine", "HLA-DQB1"): "candidate_pgx",
    ("succimer", "MTHFR"): "unsupported",
}

FULL_SCREEN_AT_OR_BELOW = 10
SAMPLE = 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shortlist",
        default="reports/v6/objective4_corr_s3/shortlist.csv",
    )
    parser.add_argument(
        "--retrieval",
        default="reports/v6/objective4_corr_s3/retrieval_v2",
    )
    parser.add_argument(
        "--out", default="reports/v6/objective4_corr_s3/ledger"
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    shortlist = pd.read_csv(args.shortlist)
    summary = pd.read_csv(
        Path(args.retrieval) / "retrieval_summary.csv"
    )

    ledger = shortlist.merge(
        summary, on=["drug_name", "gene_symbol"], how="left"
    )
    missing = ledger["total_matches"].isna().sum()
    if missing:
        raise SystemExit(
            f"{missing} shortlisted pairs absent from retrieval"
        )

    ledger["relationship"] = [
        RELATIONSHIP.get((d, g), "UNCLASSIFIED")
        for d, g in zip(ledger.drug_name, ledger.gene_symbol)
    ]
    unclassified = ledger[
        ledger.relationship.eq("UNCLASSIFIED")
    ]
    if len(unclassified):
        print("UNCLASSIFIED pairs -- add them to RELATIONSHIP:")
        for row in unclassified.itertuples(index=False):
            print(f"  {row.drug_name} / {row.gene_symbol}")

    ledger["evidence_tier"] = [
        "none" if total == 0
        else "full" if total <= FULL_SCREEN_AT_OR_BELOW
        else "sampled"
        for total in ledger.total_matches
    ]
    ledger["broad_tier_only"] = (
        (ledger.total_matches > 0) & (ledger.total_specific == 0)
    )

    columns = [
        "candidate", "drug_name", "gene_symbol", "relationship",
        "evidence_tier", "total_matches", "total_specific",
        "broad_only_matches", "broad_tier_only",
        "with_abstract", "published_after_snapshot",
        "popularity_rank", "gene_support_max",
        "median_model_rank", "climb",
        "seeds_nominating", "seeds_eligible",
    ]
    columns = [c for c in columns if c in ledger.columns]
    ledger[columns].to_csv(out_dir / "ledger.csv", index=False)

    # Abstracts to read, oldest first so the sample is stable.
    to_screen = []
    pairs_dir = Path(args.retrieval) / "pairs"
    for row in ledger.itertuples(index=False):
        if row.total_matches == 0:
            continue
        slug = f"{row.drug_name}__{row.gene_symbol}".replace(
            "/", "-"
        )
        path = pairs_dir / f"{slug}.json"
        if not path.is_file():
            print(f"  no record file for {slug}")
            continue
        records = json.loads(path.read_text())["records"]
        records.sort(key=lambda r: (r.get("year") or "", r["PMID"]))
        chosen = (
            records if row.evidence_tier == "full"
            else records[:SAMPLE]
        )
        for record in chosen:
            to_screen.append({
                "drug_name": row.drug_name,
                "gene_symbol": row.gene_symbol,
                "relationship": row.relationship,
                "evidence_tier": row.evidence_tier,
                "matched_tier": record.get("matched_tier", ""),
                "PMID": record["PMID"],
                "year": record.get("year", ""),
                "journal": record.get("journal", ""),
                "title": record.get("title", ""),
                "abstract": record.get("abstract", ""),
                "screen_verdict": "",
                "screen_note": "",
            })

    screening = pd.DataFrame(to_screen)
    screening.to_csv(out_dir / "to_screen.csv", index=False)

    print("\n" + "=" * 62)
    print("LEDGER")
    print("=" * 62)
    print(ledger.groupby(
        ["relationship", "evidence_tier"]
    ).size().rename("pairs").to_string())
    print(f"\npairs              {len(ledger)}")
    print(f"records retrieved  "
          f"{int(ledger.total_matches.sum())}")
    print(f"abstracts to read  {len(screening)}")
    print(f"broad-tier only    "
          f"{int(ledger.broad_tier_only.sum())}")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
