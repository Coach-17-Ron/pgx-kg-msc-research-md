"""Rebuild the ClinPGx gene identifier candidate table.

Why this script exists
----------------------
data/processed/gene_mapping/clinpgx_gene_identifier_candidates.csv
is read by map_clinpgx_to_string.py, build_string_extended.py and
build_reactome_layer.py, but no committed script produces it. It
was created interactively during the v5 work and the producer was
never saved.

That file holds 1,717 genes, which is the candidate ranking
universe for every model in the study. Every reported MRR,
Hits@K and Recall@10 is computed over it. A rebuild from raw
sources cannot be claimed while an input of that importance has
no producer, so this script reconstructs it.

Derivation
----------
Genes are taken from the relationship entity registry, which
records every entity appearing in a ClinPGx relationship. Those
are joined to the raw gene catalogue on the PharmGKB accession
to attach external identifiers. A gene present in a relationship
but absent from the catalogue cannot be mapped to STRING and is
flagged for manual resolution.

Verification
------------
--verify compares the rebuilt table against an existing copy,
column by column, and reports the first differing rows.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REGISTRY = Path(
    "data/processed/clinpgx_v1/relationship_entity_registry.csv"
)
CATALOGUE = Path("data/raw/clinpgx/genes.tsv")
OUT = Path("data/processed/gene_mapping")
NAME = "clinpgx_gene_identifier_candidates.csv"

COLUMNS = [
    "node_key",
    "source_id",
    "display_name",
    "PharmGKB Accession Id",
    "Symbol",
    "NCBI Gene ID",
    "HGNC ID",
    "Ensembl Id",
    "Cross-references",
    "mapping_status",
]

CATALOGUE_COLUMNS = [
    "PharmGKB Accession Id",
    "Symbol",
    "NCBI Gene ID",
    "HGNC ID",
    "Ensembl Id",
    "Cross-references",
]

READY = "ready_for_external_mapping"
MANUAL = "requires_manual_resolution"


def read_csv(path, **kwargs):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False, **kwargs
    )


def build(display_source):
    registry = read_csv(REGISTRY)
    catalogue = read_csv(CATALOGUE, sep="\t")

    missing = [
        c for c in CATALOGUE_COLUMNS
        if c not in catalogue.columns
    ]
    if missing:
        raise SystemExit(
            f"genes.tsv is missing columns: {missing}"
        )

    genes = registry[
        registry["entity_type"].eq("Gene")
    ].copy()

    if genes.empty:
        raise SystemExit(
            "No Gene rows in the relationship entity registry"
        )
    if genes["entity_id"].duplicated().any():
        genes = genes.drop_duplicates("entity_id")

    genes = genes.sort_values("entity_id").reset_index(
        drop=True
    )

    frame = pd.DataFrame({
        "node_key": "Gene:" + genes["entity_id"],
        "source_id": genes["entity_id"],
        "_registry_name": genes["relationship_name"].values,
    })

    if display_source == "catalogue_name":
        frame["display_name"] = genes.get(
            "catalogue_name", pd.Series("", index=genes.index)
        ).values
    elif display_source == "relationship_name":
        frame["display_name"] = genes["relationship_name"].values
    else:
        frame["display_name"] = ""

    subset = catalogue[CATALOGUE_COLUMNS].drop_duplicates(
        "PharmGKB Accession Id"
    )

    frame = frame.merge(
        subset,
        how="left",
        left_on="source_id",
        right_on="PharmGKB Accession Id",
    ).fillna("")

    if display_source == "catalogue_Name":
        names = catalogue[
            ["PharmGKB Accession Id", "Name"]
        ].drop_duplicates("PharmGKB Accession Id")
        frame = frame.drop(columns=["display_name"]).merge(
            names,
            how="left",
            on="PharmGKB Accession Id",
        ).rename(columns={"Name": "display_name"}).fillna("")

    # A gene absent from the catalogue has no Name, so the
    # registry relationship name is the only label available.
    blank = frame["display_name"].eq("")
    frame.loc[blank, "display_name"] = frame.loc[
        blank, "_registry_name"
    ]

    frame["mapping_status"] = frame[
        "PharmGKB Accession Id"
    ].map(lambda v: MANUAL if v == "" else READY)

    return frame[COLUMNS]


def compare(built, reference_path):
    reference = read_csv(reference_path)

    print(f"\nreference: {reference_path}")
    print(f"  rows  built {len(built)}  reference "
          f"{len(reference)}")

    if list(reference.columns) != COLUMNS:
        print("  column order differs:")
        print(f"    reference: {list(reference.columns)}")
        return False

    merged = built.merge(
        reference,
        on="node_key",
        how="outer",
        suffixes=("_built", "_ref"),
        indicator=True,
    )

    only_built = int((merged["_merge"] == "left_only").sum())
    only_ref = int((merged["_merge"] == "right_only").sum())
    if only_built or only_ref:
        print(f"  node_key only in built: {only_built}")
        print(f"  node_key only in reference: {only_ref}")
        for side, label in (
            ("left_only", "built"), ("right_only", "reference")
        ):
            sample = merged.loc[
                merged["_merge"] == side, "node_key"
            ].head(5).tolist()
            if sample:
                print(f"    {label} examples: {sample}")

    shared = merged[merged["_merge"] == "both"]
    print(f"  shared rows: {len(shared)}")

    clean = True
    for column in COLUMNS:
        if column == "node_key":
            continue
        a = shared[f"{column}_built"]
        b = shared[f"{column}_ref"]
        differing = int((a != b).sum())
        status = "ok" if differing == 0 else f"{differing} differ"
        print(f"    {column:<24} {status}")
        if differing:
            clean = False
            examples = shared.loc[
                a != b,
                ["node_key", f"{column}_built", f"{column}_ref"]
            ].head(3)
            for row in examples.itertuples(index=False):
                print(
                    f"        {row[0]}\n"
                    f"          built: {str(row[1])[:70]!r}\n"
                    f"          ref  : {str(row[2])[:70]!r}"
                )

    return clean and not only_built and not only_ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", default=None)
    parser.add_argument(
        "--display-source",
        default="catalogue_Name",
        choices=[
            "catalogue_Name",
            "catalogue_name",
            "relationship_name",
            "blank",
        ],
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    for path in (REGISTRY, CATALOGUE):
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")

    built = build(args.display_source)

    print("=" * 64)
    print("GENE IDENTIFIER CANDIDATES (v6 rebuild)")
    print("=" * 64)
    print(f"registry   : {REGISTRY}")
    print(f"catalogue  : {CATALOGUE}")
    print(f"display    : {args.display_source}")
    print(f"\nrows: {len(built)}")
    print(
        "mapping_status: "
        f"{built['mapping_status'].value_counts().to_dict()}"
    )
    for column in ("Symbol", "NCBI Gene ID", "HGNC ID",
                   "Ensembl Id"):
        blank = int((built[column] == "").sum())
        print(f"  blank {column!r}: {blank}")

    matched = True
    if args.verify:
        matched = compare(built, Path(args.verify))
        print()
        if matched:
            print("VERIFIED: rebuild reproduces the reference "
                  "exactly.")
        else:
            print("MISMATCH: see the per-column report above.")

    if args.write:
        if args.verify and not matched:
            raise SystemExit(
                "Refusing to write a table that does not match "
                "the reference. Resolve the differences first."
            )
        OUT.mkdir(parents=True, exist_ok=True)
        target = OUT / NAME
        if target.exists():
            raise SystemExit(f"Refusing to overwrite {target}")
        built.to_csv(target, index=False)
        print(f"\nWrote {target}")
    else:
        print("\nNot written. Pass --write once verified.")

    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
