from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import re
import pandas as pd

RAW = Path("data/raw/reactome")
GRAPH = Path("artifacts/graphs/clinpgx_string_extended_v1")
MAP = Path("data/processed/gene_mapping")
OUT = Path("artifacts/graphs/reactome_human_layer_v1")

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite versioned artifact: {OUT}"
    )

def read_tsv(path, names):
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=names,
        dtype=str,
        keep_default_na=False
    )

def normalise_ensembl(value):
    value = str(value).strip()
    value = re.sub(r"\.\d+$", "", value)
    return value if re.fullmatch(r"ENSG\d{11}", value) else ""

nodes = pd.read_csv(
    GRAPH / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

candidates = pd.read_csv(
    MAP / "clinpgx_gene_identifier_candidates.csv",
    dtype=str,
    keep_default_na=False
)

# Original ClinPGx genes.
original = candidates[
    ["node_key", "Ensembl Id"]
].copy()

original.columns = ["node_key", "ensembl_gene_id"]
original["ensembl_gene_id"] = (
    original["ensembl_gene_id"]
    .map(normalise_ensembl)
)

# External STRING-derived gene nodes.
external = nodes.loc[
    nodes["node_key"].str.startswith("GeneEnsembl:"),
    ["node_key", "ensembl_gene_id"]
].copy()

external["ensembl_gene_id"] = (
    external["ensembl_gene_id"]
    .map(normalise_ensembl)
)

gene_map = pd.concat(
    [original, external],
    ignore_index=True
)

gene_map = gene_map[
    gene_map["ensembl_gene_id"] != ""
].drop_duplicates()

graph_keys = set(nodes["node_key"])
assert set(gene_map["node_key"]).issubset(graph_keys)

# Check whether an Ensembl gene corresponds to more
# than one graph node. Do not silently merge identities.
gene_counts = gene_map.groupby(
    "ensembl_gene_id"
)["node_key"].nunique()

conflicting_ids = set(
    gene_counts[gene_counts > 1].index
)

conflicts = gene_map[
    gene_map["ensembl_gene_id"].isin(conflicting_ids)
].copy()

# Exclude conflicts pending manual resolution.
gene_map = gene_map[
    ~gene_map["ensembl_gene_id"].isin(conflicting_ids)
]

assert gene_map["node_key"].is_unique
assert gene_map["ensembl_gene_id"].is_unique

ensembl_to_node = dict(zip(
    gene_map["ensembl_gene_id"],
    gene_map["node_key"]
))

print("=== GENE MAPPING ===")
print("Graph nodes:", len(nodes))
print("Usable gene mappings:", len(gene_map))
print("Conflicting Ensembl identifiers:", len(conflicting_ids))

# Reactome pathway dictionary.
pathways = read_tsv(
    RAW / "ReactomePathways.txt",
    ["pathway_id", "pathway_name", "species"]
)

human_pathways = pathways[
    (pathways["species"] == "Homo sapiens")
    & pathways["pathway_id"].str.startswith("R-HSA-")
].copy()

assert human_pathways["pathway_id"].is_unique

human_ids = set(human_pathways["pathway_id"])

print("Human Reactome pathways:", len(human_ids))

# Stream the large gene-pathway mapping file.
records = set()
evidence_counter = Counter()
matching_rows = 0

reader = pd.read_csv(
    RAW / "Ensembl2Reactome.txt",
    sep="\t",
    header=None,
    names=[
        "ensembl_id",
        "pathway_id",
        "url",
        "pathway_name",
        "evidence_code",
        "species",
    ],
    dtype=str,
    keep_default_na=False,
    chunksize=100000,
)

for chunk in reader:
    chunk = chunk[
        (chunk["species"] == "Homo sapiens")
        & chunk["pathway_id"].isin(human_ids)
    ].copy()

    chunk["ensembl_id"] = (
        chunk["ensembl_id"].map(normalise_ensembl)
    )

    chunk = chunk[
        chunk["ensembl_id"].isin(ensembl_to_node)
    ]

    matching_rows += len(chunk)

    for ensembl, pathway, evidence in chunk[
        ["ensembl_id", "pathway_id", "evidence_code"]
    ].itertuples(index=False, name=None):
        gene = ensembl_to_node[ensembl]
        records.add((gene, pathway, evidence))
        evidence_counter[evidence] += 1

if not records:
    raise RuntimeError(
        "No matching human gene-pathway memberships. "
        "Check identifier formats and file contents."
    )

membership = pd.DataFrame(
    sorted(records),
    columns=["gene_node", "pathway_id", "evidence_code"]
)

# Keep one edge per gene-pathway pair, retaining all
# evidence codes as a separate field.
membership = (
    membership.groupby(
        ["gene_node", "pathway_id"],
        as_index=False
    )
    .agg(
        evidence_codes=(
            "evidence_code",
            lambda values: "|".join(sorted(set(values)))
        )
    )
)

membership["pathway_node"] = (
    "PathwayReactome:" + membership["pathway_id"]
)

membership["relation_type"] = "participates_in_pathway"
membership["source_database"] = "Reactome"

# Introduce only pathway nodes with observed
# membership to the existing gene network.
used_pathways = set(membership["pathway_id"])

pathway_nodes = human_pathways[
    human_pathways["pathway_id"].isin(used_pathways)
].copy()

pathway_nodes["node_key"] = (
    "PathwayReactome:" + pathway_nodes["pathway_id"]
)

pathway_nodes["node_type"] = "Pathway"
pathway_nodes["source_database"] = "Reactome"

# Preserve human hierarchy separately. We will
# decide whether/how to include it in the graph
# during the next graph-schema assessment.
hierarchy = read_tsv(
    RAW / "ReactomePathwaysRelation.txt",
    ["parent_pathway_id", "child_pathway_id"]
)

hierarchy = hierarchy[
    hierarchy["parent_pathway_id"].isin(human_ids)
    & hierarchy["child_pathway_id"].isin(human_ids)
].drop_duplicates()

active_hierarchy = hierarchy[
    hierarchy["parent_pathway_id"].isin(used_pathways)
    & hierarchy["child_pathway_id"].isin(used_pathways)
].copy()

assert pathway_nodes["node_key"].is_unique
assert membership[[
    "gene_node", "pathway_id"
]].duplicated().sum() == 0

OUT.mkdir(parents=True)

gene_map.to_csv(
    OUT / "gene_ensembl_mapping.csv",
    index=False
)

conflicts.to_csv(
    OUT / "gene_identifier_conflicts.csv",
    index=False
)

pathway_nodes.to_csv(
    OUT / "pathway_nodes.csv",
    index=False
)

membership.to_csv(
    OUT / "gene_pathway_memberships.csv",
    index=False
)

hierarchy.to_csv(
    OUT / "human_pathway_hierarchy.csv",
    index=False
)

active_hierarchy.to_csv(
    OUT / "active_pathway_hierarchy.csv",
    index=False
)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

manifest = {
    "layer": "reactome_human_layer_v1",
    "existing_graph_nodes": len(nodes),
    "usable_gene_mappings": len(gene_map),
    "conflicting_ensembl_ids": len(conflicting_ids),
    "human_pathways_in_source": len(human_ids),
    "added_pathway_nodes": len(pathway_nodes),
    "unique_gene_pathway_edges": len(membership),
    "genes_with_pathway_memberships": (
        membership["gene_node"].nunique()
    ),
    "source_matching_rows": matching_rows,
    "human_hierarchy_edges": len(hierarchy),
    "hierarchy_edges_between_active_pathways": (
        len(active_hierarchy)
    ),
    "evidence_codes": dict(evidence_counter),
    "membership_sha256": digest(
        OUT / "gene_pathway_memberships.csv"
    ),
    "mapping_policy": (
        "Human Reactome R-HSA pathways; exact Ensembl "
        "gene matches; conflicts excluded; direct mapping "
        "file memberships only"
    ),
    "warning": (
        "Evidence layer only. Not a training graph. "
        "Source gene-to-pathway assertions must be "
        "audited for evidence provenance and leakage."
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== HUMAN REACTOME LAYER ===")
print("New pathway nodes:", len(pathway_nodes))
print("Gene-pathway membership edges:", len(membership))
print(
    "Genes with pathway membership:",
    membership["gene_node"].nunique()
)
print("Human pathway hierarchy edges:", len(hierarchy))
print(
    "Active hierarchy edges:",
    len(active_hierarchy)
)
print("\nSUCCESS: Reactome layer constructed.")
