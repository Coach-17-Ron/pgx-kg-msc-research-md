from pathlib import Path
from collections import defaultdict
import pandas as pd

ROOT = Path("data/raw/string")
OUT = Path("data/processed/gene_mapping")
OUT.mkdir(parents=True, exist_ok=True)

genes = pd.read_csv(
    OUT / "clinpgx_gene_identifier_candidates.csv",
    dtype=str,
    keep_default_na=False,
)

aliases_path = (
    ROOT / "9606.protein.aliases.v12.5.txt.gz"
)

info_path = (
    ROOT / "9606.protein.info.v12.5.txt.gz"
)

assert genes["node_key"].is_unique

# Build exact identifier lookup tables.
identifiers = defaultdict(set)

for row in genes.itertuples(index=False):
    gene = row.node_key

    ensembl = str(getattr(row, "_4", "")).strip() if False else ""

# Use named columns to avoid tuple-name conversions.
for _, row in genes.iterrows():
    gene = row["node_key"]

    for field, id_type in [
        ("Ensembl Id", "ensembl_gene"),
        ("NCBI Gene ID", "ncbi_gene"),
        ("HGNC ID", "hgnc"),
    ]:
        value = row[field].strip()
        if value:
            identifiers[(id_type, value)].add(gene)

print("ClinPGx gene records:", len(genes))
print("Identifier lookup entries:", len(identifiers))

protein_info = pd.read_csv(
    info_path,
    sep="\t",
    compression="gzip",
    dtype=str,
    keep_default_na=False,
)

valid_proteins = set(
    protein_info["#string_protein_id"]
)

matches = set()
source_examples = defaultdict(set)

reader = pd.read_csv(
    aliases_path,
    sep="\t",
    compression="gzip",
    dtype=str,
    keep_default_na=False,
    chunksize=150000,
)

for chunk_number, chunk in enumerate(reader, start=1):

    for protein, alias, source in chunk[
        ["#string_protein_id", "alias", "source"]
    ].itertuples(index=False, name=None):

        if protein not in valid_proteins:
            continue

        # Ensembl gene IDs have their own identifier syntax.
        if alias.startswith("ENSG"):
            kind = "ensembl_gene"

        # HGNC IDs carry a namespace prefix.
        elif alias.startswith("HGNC:"):
            kind = "hgnc"

        # Numeric identifiers are ambiguous without provenance.
        elif alias.isdigit() and any(
            term in source.lower()
            for term in ("ncbi", "entrez", "geneid")
        ):
            kind = "ncbi_gene"

        else:
            continue

        genes_for_alias = identifiers.get(
            (kind, alias), set()
        )

        for gene in genes_for_alias:
            matches.add((
                gene, protein, kind, alias, source
            ))
            if len(source_examples[kind]) < 10:
                source_examples[kind].add(source)

    if chunk_number % 10 == 0:
        print(
            f"Processed {chunk_number} alias chunks; "
            f"matched records: {len(matches)}"
        )

columns = [
    "node_key",
    "string_protein_id",
    "identifier_type",
    "matched_alias",
    "alias_source",
]

mapping = pd.DataFrame(
    sorted(matches),
    columns=columns,
)

mapping.to_csv(
    OUT / "clinpgx_string_mapping_evidence.csv",
    index=False,
)

# Assess mappings in both directions.
gene_to_proteins = (
    mapping.groupby("node_key")["string_protein_id"]
    .nunique()
)

protein_to_genes = (
    mapping.groupby("string_protein_id")["node_key"]
    .nunique()
)

ambiguous_proteins = set(
    protein_to_genes[protein_to_genes > 1].index
)

clean = mapping[
    ~mapping["string_protein_id"].isin(
        ambiguous_proteins
    )
].copy()

clean = clean.drop_duplicates(
    ["node_key", "string_protein_id"]
)

clean.to_csv(
    OUT / "clinpgx_string_mapping_unambiguous.csv",
    index=False,
)

print("\n=== STRING MAPPING AUDIT ===")
print("ClinPGx graph genes:", len(genes))
print("Genes with at least one candidate mapping:",
      gene_to_proteins.size)
print("Unambiguously mapped genes:",
      clean["node_key"].nunique())
print("Unique mapped STRING proteins:",
      clean["string_protein_id"].nunique())
print("Proteins mapping to multiple ClinPGx genes:",
      len(ambiguous_proteins))

print("\nGenes with multiple STRING proteins:")
print(int((gene_to_proteins > 1).sum()))

print("\nMapping evidence by identifier type:")
print(
    mapping["identifier_type"]
    .value_counts()
    .to_string()
)

print("\nMatched alias source examples:")
for kind, examples in source_examples.items():
    print(kind, sorted(examples))

unmapped = genes[
    ~genes["node_key"].isin(
        clean["node_key"]
    )
]

unmapped.to_csv(
    OUT / "clinpgx_string_unmapped_genes.csv",
    index=False,
)

print("\nUnmapped genes:", len(unmapped))
print(
    unmapped[
        ["node_key", "display_name",
         "NCBI Gene ID", "HGNC ID", "Ensembl Id"]
    ].head(20).to_string(index=False)
)

print("\nSTRING mapping audit completed.")
