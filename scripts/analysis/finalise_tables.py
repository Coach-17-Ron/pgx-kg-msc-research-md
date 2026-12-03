"""Put the dissertation tables into one naming scheme and rebuild two.

Three jobs.

1.  Rename the supplementary tables. The frozen set uses four schemes
    at once (doubled prefixes such as O1_O1_, single O3_ prefixes,
    Table_O2_ and Table_O4_), so a reader cannot tell the ordering
    from the filenames. Everything becomes S1 to Sn grouped by
    objective, with an index table mapping new names to old.

2.  Replace old Figure 4.9 with a table. Three stacked bars carrying
    three totals is not a figure, and its title claimed biological
    context that an incident-edge count cannot establish.

3.  Rebuild Table 4.5 with the gene-popularity rank attached, since
    without it a reader cannot tell whether a case study reflects
    drug-specific inference or the candidate prior.

Nothing is deleted. Renamed copies are written to a new directory and
the originals are left in place, so the frozen set stays frozen.

Usage
-----
    python scripts/analysis/finalise_tables.py \
        --frozen artifacts/phase_c/dissertation_results_FROZEN_v2 \
        --popularity artifacts/baselines/gene_popularity_v3 \
        --out artifacts/phase_c/tables_final
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd

# Curated order and titles. Keys are the frozen filenames; order here
# is the order the supplementary tables will be numbered in, grouped
# by objective and then by how they are referred to in the chapter.
PLAN = [
    ("O1_O1_Graph_Statistics_Verified.csv",
     "Knowledge graph summary statistics"),
    ("O1_O1_Node_Counts_By_Seed.csv",
     "Node counts by node type and split"),
    ("O1_O1_Complete_Relation_Inventory.csv",
     "Complete relation inventory"),
    ("O1_Relation_Source_Inventory.csv",
     "Directed edge counts by relation, source and split"),
    ("O1_O1_Relation_Counts_Across_Five_Views.csv",
     "Relation counts across the five graph views"),

    ("Table_O2_Heldout_Per_Seed.csv",
     "Held-out test metrics by model and split"),
    ("Table_O2_Five_Metric_Performance.csv",
     "Held-out test performance across five metrics"),
    ("Table_O2_Numeric_Performance_Mean_SD.csv",
     "Held-out test performance, mean and standard deviation"),
    ("Table_O2_Validation_Test_MRR.csv",
     "Validation and held-out test MRR by model"),

    ("O3_Graph_Effect_Five_Seeds.csv",
     "Graph contribution by model and split"),
    ("O3_Graph_Effect_Mean_SD.csv",
     "Graph contribution, mean and standard deviation"),
    ("O3_O3_RGCN_Source_Ablation_Per_Seed.csv",
     "RGCN source-ablation effects by split"),
    ("O3_RGCN_Associated_Only_Per_Seed.csv",
     "Associated-only ClinPGx condition by split"),
    ("O3_RGCN_Associated_Only_Summary.csv",
     "Associated-only ClinPGx condition, summary"),
    ("O3_O3_Molecular_Perturbations_Seed17_Cases.csv",
     "Molecular feature perturbations, split 17"),
    ("O3_RGCN_Molecular_Reliance_Source_Verified.csv",
     "RGCN molecular reliance, source verified"),

    ("O4_O4_Evidence_Counts_By_Source.csv",
     "Incident edge counts by source for the audited genes"),
    ("O4_O4_Original_Gene_Centred_Evidence.csv",
     "Incident edge counts by relation for the audited genes"),
    ("O4_O4_Original_Phenotype_Evidence_Records.csv",
     "Phenotype evidence records for the audited pairs"),
    ("O4_O4_Original_Publication_Overlap.csv",
     "Publication overlap between selected PMIDs and the graph"),
    ("Table_O4_Biological_Evidence_Assessment.csv",
     "Biological evidence assessment for the audited pairs"),
]

# Known redundancy. These two hold the same six rows and differ only in
# float precision, so only the first is carried into the final set.
SUPERSEDED = {
    "O2_O2_Table5_Validation_Test_Comparison.csv":
        "Table_O2_Validation_Test_MRR.csv",
}


def normalised_hash(path):
    frame = pd.read_csv(path, dtype=str).fillna("")
    payload = ("|".join(sorted(frame.columns)) + "||" +
               "|".join(sorted("~".join(r) for r in frame.values)))
    return hashlib.md5(payload.encode()).hexdigest(), frame.shape


def rename_supplementary(frozen, out_dir):
    src = frozen / "04_Supplementary_Tables"
    dst = out_dir / "supplementary"
    dst.mkdir(parents=True, exist_ok=True)

    present = {p.name for p in src.glob("*.csv")}
    planned = {name for name, _ in PLAN}
    missing = planned - present
    extra = present - planned - set(SUPERSEDED)

    index, n = [], 0
    for old, title in PLAN:
        path = src / old
        if not path.is_file():
            continue
        n += 1
        new = f"S{n}_{title.replace(' ', '_').replace(',', '')}.csv"
        shutil.copy2(path, dst / new)
        digest, shape = normalised_hash(path)
        index.append({
            "supplementary_table": f"S{n}",
            "title": title,
            "filename": new,
            "frozen_source": old,
            "rows": shape[0],
            "columns": shape[1],
            "content_md5": digest,
        })

    for old, kept_by in SUPERSEDED.items():
        if old in present:
            index.append({
                "supplementary_table": "",
                "title": f"superseded, same content as {kept_by}",
                "filename": "",
                "frozen_source": old,
                "rows": "", "columns": "", "content_md5": "",
            })

    frame = pd.DataFrame(index)
    frame.to_csv(dst / "S0_Index_of_supplementary_tables.csv", index=False)

    print(f"  renamed {n} tables into {dst}")
    if SUPERSEDED:
        print(f"  marked {len(SUPERSEDED)} superseded and did not carry "
              "them forward")
    if missing:
        print(f"  WARNING planned but absent: {sorted(missing)}")
    if extra:
        print(f"  WARNING present but unplanned, not carried forward: "
              f"{sorted(extra)}")
    return frame


def build_gene_centred_table(frozen, out_dir):
    """Old Figure 4.9 as a table, with an honest column heading."""
    src = (frozen / "04_Supplementary_Tables" /
           "O4_O4_Original_Gene_Centred_Evidence.csv")
    if not src.is_file():
        print("  skipped gene-centred table: source absent")
        return None
    frame = pd.read_csv(src)
    counts = (frozen / "04_Supplementary_Tables" /
              "O4_O4_Evidence_Counts_By_Source.csv")
    if counts.is_file():
        by_source = pd.read_csv(counts)
        frame = frame.merge(by_source, on="Case", how="left",
                            suffixes=("", "_grouped"))
    frame = frame.rename(columns={
        "Case": "Audited pair",
        "Gene": "Gene product",
        "Incident edges": "Incident edges in the graph",
    })
    path = out_dir / "Table_4_9_Incident_Edges_For_Audited_Genes.csv"
    frame.to_csv(path, index=False)
    print(f"  wrote {path.name} (replaces old Figure 4.9)")
    return frame


def build_case_table(frozen, popularity, out_dir):
    """Table 4.5 with popularity rank and symbol attached."""
    src = (frozen / "03_Main_Tables" /
           "Table_4_5_Biological_Evidence_Assessment.csv")
    if not src.is_file():
        src = (frozen / "04_Supplementary_Tables" /
               "Table_O4_Biological_Evidence_Assessment.csv")
    ranks_path = Path(popularity) / "case_study_ranks.csv"
    if not src.is_file() or not ranks_path.is_file():
        print("  skipped case table: evidence or rank file absent")
        return None

    evidence = pd.read_csv(src)
    ranks = pd.read_csv(ranks_path)
    ranks["Gene"] = ranks["gene_symbol"]
    merged = evidence.merge(
        ranks[["Gene", "popularity_rank", "rank_min", "rank_max",
               "train_drugs", "percentile"]],
        on="Gene", how="left",
    )

    def attribution(row):
        if pd.isna(row.get("popularity_rank")):
            return "unknown, gene not in the candidate prior"
        if row["rank_min"] == 1 and row["rank_max"] == 1:
            return "No, gene is rank 1 of the prior in every split"
        if row["percentile"] <= 2:
            return "Unclear, gene is in the top 2% of the prior"
        return "Possibly, gene is outside the top 5% of the prior"

    def independence(row):
        overlaps = str(row.get("Selected PMID overlaps graph", "")).strip()
        if overlaps.lower() == "true":
            return "No, supporting publication is inside the graph"
        if not pd.isna(row.get("percentile")) and row["percentile"] <= 2:
            return "No, gene rank in the prior precludes attribution"
        return "No, see independence caveat"

    merged["Attributable to drug-specific inference"] = merged.apply(
        attribution, axis=1)
    merged["Independent validation established"] = merged.apply(
        independence, axis=1)
    merged = merged.rename(columns={
        "popularity_rank": "Popularity rank (mean)",
        "rank_min": "Popularity rank (min)",
        "rank_max": "Popularity rank (max)",
        "train_drugs": "Training drugs for this gene",
        "percentile": "Percentile of the prior",
    })

    path = out_dir / "Table_4_5_Biological_Evidence_With_Prior.csv"
    merged.to_csv(path, index=False)
    print(f"  wrote {path.name} (replaces Table 4.5)")
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen",
        default="artifacts/phase_c/dissertation_results_FROZEN_v2")
    parser.add_argument(
        "--popularity", default="artifacts/baselines/gene_popularity_v3")
    parser.add_argument("--out", default="artifacts/phase_c/tables_final")
    args = parser.parse_args()

    frozen = Path(args.frozen)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("FINALISE TABLES")
    print("\n1. Supplementary table naming")
    rename_supplementary(frozen, out_dir)

    print("\n2. Old Figure 4.9 as a table")
    build_gene_centred_table(frozen, out_dir)

    print("\n3. Table 4.5 with the gene prior attached")
    build_case_table(frozen, args.popularity, out_dir)

    print(f"\nWrote {out_dir}. Originals in {frozen} are untouched.")


if __name__ == "__main__":
    main()
