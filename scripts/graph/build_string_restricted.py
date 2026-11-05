from pathlib import Path
import hashlib
import json
import pandas as pd

BASE = Path("data/processed/gene_mapping")
RAW = Path("data/raw/string")
OUT = Path("artifacts/graphs/string_restricted_v1")
OUT.mkdir(parents=True, exist_ok=True)

mapping = pd.read_csv(
    BASE / "clinpgx_string_mapping_unambiguous.csv",
    dtype=str,
    keep_default_na=False
)

mapping = mapping[
    ["node_key", "string_protein_id"]
].drop_duplicates()

# First experiment: strict one-gene-to-one-protein mapping.
gene_counts = mapping.groupby("node_key")[
    "string_protein_id"
].nunique()

single_genes = set(
    gene_counts[gene_counts == 1].index
)

mapping = mapping[
    mapping["node_key"].isin(single_genes)
].copy()

protein_counts = mapping.groupby("string_protein_id")[
    "node_key"
].nunique()

single_proteins = set(
    protein_counts[protein_counts == 1].index
)

mapping = mapping[
    mapping["string_protein_id"].isin(single_proteins)
].copy()

assert mapping["node_key"].is_unique
assert mapping["string_protein_id"].is_unique

protein_to_gene = dict(zip(
    mapping["string_protein_id"],
    mapping["node_key"]
))

print("Eligible ClinPGx genes:", len(mapping))

path = (
    RAW /
    "9606.protein.links.detailed.v12.5.txt.gz"
)

score_threshold = 900
frames = []
total_high_confidence = 0

reader = pd.read_csv(
    path,
    sep=r"\s+",
    compression="gzip",
    chunksize=200000,
)

required = {
    "protein1", "protein2", "combined_score",
    "experimental", "database", "coexpression",
    "textmining", "neighborhood", "fusion",
    "cooccurence",
}

assert required.issubset(reader._engine.names), (
    "Unexpected STRING detailed-link columns"
)

for chunk in reader:
    high = chunk[
        chunk["combined_score"] >= score_threshold
    ].copy()

    total_high_confidence += len(high)

    high = high[
        high["protein1"].isin(protein_to_gene)
        & high["protein2"].isin(protein_to_gene)
    ].copy()

    if high.empty:
        continue

    high["gene1"] = high["protein1"].map(
        protein_to_gene
    )
    high["gene2"] = high["protein2"].map(
        protein_to_gene
    )

    high = high[
        high["gene1"] != high["gene2"]
    ].copy()

    if high.empty:
        continue

    # Canonical order for the functional association pair.
    left_first = high["gene1"] <= high["gene2"]

    high["node_a"] = high["gene1"].where(
        left_first, high["gene2"]
    )
    high["node_b"] = high["gene2"].where(
        left_first, high["gene1"]
    )

    frames.append(high[[
        "node_a", "node_b", "combined_score",
        "experimental", "database", "coexpression",
        "textmining", "neighborhood", "fusion",
        "cooccurence",
    ]])

if not frames:
    raise RuntimeError(
        "No STRING associations survived filtering. "
        "Inspect identifier mappings before continuing."
    )

combined = pd.concat(frames, ignore_index=True)

# STRING files may contain both protein orientations.
# Keep maximum evidence scores for each unordered gene pair.
score_columns = [
    "combined_score", "experimental",
    "database", "coexpression", "textmining",
    "neighborhood", "fusion", "cooccurence"
]

edges = (
    combined.groupby(
        ["node_a", "node_b"],
        as_index=False
    )[score_columns]
    .max()
)

edges = edges.sort_values(
    ["node_a", "node_b"]
).reset_index(drop=True)

edges["source"] = "STRING_v12.5"
edges["relation_type"] = "functional_association"

output = OUT / "string_gene_edges.csv"
edges.to_csv(output, index=False)

core = pd.read_csv(
    "artifacts/graphs/clinpgx_core_v1/edges.csv",
    usecols=["node_a", "node_b", "relation_family"],
    dtype=str
)

core_gg = core[
    core["relation_family"] == "Gene__Gene"
][["node_a", "node_b"]].drop_duplicates()

overlap = edges.merge(
    core_gg.assign(in_core=True),
    on=["node_a", "node_b"],
    how="left"
)

overlap["in_core"] = (
    overlap["in_core"].fillna(False)
)

print("\n=== RESTRICTED STRING NETWORK ===")
print("High-confidence protein-link rows:",
      total_high_confidence)
print("ClinPGx genes with retained STRING edges:",
      len(set(edges["node_a"]) | set(edges["node_b"])))
print("Unique high-confidence gene pairs:", len(edges))
print("Pairs already present in core gene-gene edges:",
      int(overlap["in_core"].sum()))
print("New gene-gene connections:",
      int((~overlap["in_core"]).sum()))

manifest = {
    "network_version": "string_restricted_v1",
    "string_version": "12.5",
    "species": 9606,
    "score_threshold": score_threshold,
    "mapping_policy": "strict one-to-one gene-protein",
    "eligible_gene_count": len(mapping),
    "gene_pair_count": len(edges),
    "overlap_with_core": int(overlap["in_core"].sum()),
    "new_gene_pairs": int((~overlap["in_core"]).sum()),
    "relation_interpretation": "functional association",
    "note": (
        "Combined and channel scores are STRING evidence "
        "scores, not independent probabilities. "
        "This is not yet a training message graph."
    )
}

(OUT / "network_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\nSaved:", output)
print("SUCCESS: STRING restricted network built.")
