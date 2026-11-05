from pathlib import Path
from collections import defaultdict, Counter
import json
import hashlib
import pandas as pd

RAW = Path("data/raw/string")
MAP = Path("data/processed/gene_mapping")
OUT = Path("artifacts/graphs/string_extended_onehop_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

MIN_NEIGHBOURS = 3
MIN_SCORE = 900

core_map = pd.read_csv(
    MAP / "clinpgx_string_mapping_unambiguous.csv",
    dtype=str, keep_default_na=False
)[["node_key", "string_protein_id"]].drop_duplicates()

gene_n = core_map.groupby("node_key")[
    "string_protein_id"
].nunique()

core_map = core_map[
    core_map.node_key.isin(gene_n[gene_n == 1].index)
]

protein_n = core_map.groupby("string_protein_id")[
    "node_key"
].nunique()

core_map = core_map[
    core_map.string_protein_id.isin(
        protein_n[protein_n == 1].index
    )
]

assert core_map.node_key.is_unique
assert core_map.string_protein_id.is_unique

core_proteins = dict(zip(
    core_map.string_protein_id,
    core_map.node_key
))

core_ids = set(core_proteins)

clinpgx = pd.read_csv(
    MAP / "clinpgx_gene_identifier_candidates.csv",
    dtype=str, keep_default_na=False
)

existing_ensembl = set(
    clinpgx["Ensembl Id"].str.strip()
) - {""}

links_path = RAW / (
    "9606.protein.links.detailed.v12.5.txt.gz"
)

def link_chunks():
    return pd.read_csv(
        links_path,
        sep=r"\s+",
        compression="gzip",
        usecols=[
            "protein1", "protein2", "combined_score",
            "experimental", "database",
            "coexpression", "textmining"
        ],
        chunksize=200000,
    )

# First pass: unique core-to-external protein pairs.
support = defaultdict(set)

for chunk in link_chunks():
    chunk = chunk.loc[
        chunk.combined_score >= MIN_SCORE
    ]

    for a, b in chunk[
        ["protein1", "protein2"]
    ].itertuples(index=False, name=None):

        if a == b:
            continue

        if (a in core_ids) == (b in core_ids):
            continue

        core = a if a in core_ids else b
        other = b if a in core_ids else a
        support[other].add(core)

candidates = {
    protein for protein, neighbours in support.items()
    if len(neighbours) >= MIN_NEIGHBOURS
}

print("Candidate external proteins:", len(candidates))

# Exact Ensembl gene aliases for candidate proteins.
protein_genes = defaultdict(set)

aliases = RAW / "9606.protein.aliases.v12.5.txt.gz"

for chunk in pd.read_csv(
    aliases,
    sep="\t",
    compression="gzip",
    dtype=str,
    keep_default_na=False,
    chunksize=200000,
):
    sub = chunk.loc[
        chunk["#string_protein_id"].isin(candidates)
        & chunk["source"].eq("Ensembl_gene")
        & chunk["alias"].str.fullmatch(
            r"ENSG[0-9]{11}(?:\.[0-9]+)?"
        )
    ]

    for protein, alias in sub[
        ["#string_protein_id", "alias"]
    ].itertuples(index=False, name=None):
        protein_genes[protein].add(alias.split(".")[0])

# Require unique protein-to-gene assignment.
unambiguous = {
    p: next(iter(g))
    for p, g in protein_genes.items()
    if len(g) == 1
}

# Require one candidate protein per external gene.
gene_counts = Counter(unambiguous.values())

resolved = {
    protein: ensembl
    for protein, ensembl in unambiguous.items()
    if gene_counts[ensembl] == 1
    and ensembl not in existing_ensembl
}

# Additional safety: no protein already in the core.
assert not (set(resolved) & core_ids)

print("Verified external gene nodes:", len(resolved))

# Second pass: build retained core-to-external links.
records = {}

for chunk in link_chunks():
    chunk = chunk.loc[
        chunk.combined_score >= MIN_SCORE
    ]

    for row in chunk.itertuples(index=False):
        a, b = row.protein1, row.protein2

        if a in core_ids and b in resolved:
            core, ext = a, b
        elif b in core_ids and a in resolved:
            core, ext = b, a
        else:
            continue

        key = (core, ext)

        if key not in records:
            records[key] = {
                "core_protein": core,
                "external_protein": ext,
                "combined_score": row.combined_score,
                "experimental": row.experimental,
                "database": row.database,
                "coexpression": row.coexpression,
                "textmining": row.textmining,
            }
        else:
            old = records[key]
            for field in [
                "combined_score", "experimental",
                "database", "coexpression", "textmining"
            ]:
                old[field] = max(
                    old[field], getattr(row, field)
                )

edges = pd.DataFrame(records.values())

if edges.empty:
    raise RuntimeError("No validated external edges")

edges["node_a"] = edges.core_protein.map(core_proteins)
edges["node_b"] = edges.external_protein.map(
    lambda p: "GeneEnsembl:" + resolved[p]
)

assert edges[["node_a", "node_b"]].duplicated().sum() == 0

used = set(edges.external_protein)

nodes = pd.DataFrame([
    {
        "node_key": "GeneEnsembl:" + resolved[p],
        "node_type": "Gene",
        "ensembl_gene_id": resolved[p],
        "string_protein_id": p,
        "source_database": "STRING_v12.5",
        "mapping_method": "unique_Ensembl_gene_alias",
        "core_neighbour_count": len(support[p]),
    }
    for p in sorted(used)
])

OUT.mkdir(parents=True)

nodes.to_csv(OUT / "external_gene_nodes.csv", index=False)
edges.to_csv(OUT / "core_external_edges.csv", index=False)

manifest = {
    "version": "string_extended_onehop_v1",
    "minimum_core_protein_neighbours": MIN_NEIGHBOURS,
    "minimum_combined_score": MIN_SCORE,
    "candidate_external_proteins": len(candidates),
    "verified_external_gene_nodes": len(nodes),
    "core_to_external_gene_edges": len(edges),
    "mapping_policy": (
        "Unique Ensembl_gene alias, unique external "
        "protein per gene, exclusion of existing ClinPGx genes"
    ),
    "warning": (
        "STRING functional associations, not direct "
        "drug-gene labels or a leakage-safe training graph"
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== EXTENDED STRING NETWORK ===")
print("New verified gene nodes:", len(nodes))
print("New core-to-external edges:", len(edges))
print("Existing ClinPGx genes connected:",
      edges.node_a.nunique())
print("Output:", OUT)
print("SUCCESS")
