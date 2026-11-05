from pathlib import Path
from collections import Counter
import hashlib
import json
import pandas as pd

ROOT = Path("artifacts/phase_c")
SOURCE = ROOT / "objective4_five_seed_shortlist_v1"
OUT = ROOT / "objective4_diversity_shortlist_v2"

if OUT.exists():
    raise FileExistsError(f"Output exists: {OUT}")

SEEDS = [17, 29, 43, 71, 101]
MAX_PER_GENE = 2
PER_SEED = 6

df = pd.read_csv(
    SOURCE / "O4_All_Seed_Top20_Candidates.csv",
    dtype={"drug_node": str, "gene_node": str},
)

required = {
    "seed", "drug_node", "gene_node",
    "model_votes_top10", "rrf_score"
}
assert required <= set(df.columns)

# Check that the saved rankings only involve eligible
# validation drugs and unannotated drug–gene pairs.
labels = pd.read_csv(
    "data/processed/clinpgx_v1/drug_gene_labels.csv",
    dtype=str
)

curated = set(zip(
    "Chemical:" + labels.drug_id,
    "Gene:" + labels.gene_id
))
assert len(curated) == 6733

split_lookup = {}
for seed in SEEDS:
    split = pd.read_csv(
        f"data/splits/v5_cold_drug_v1/seed_{seed}.csv",
        dtype=str
    )
    split_lookup[seed] = dict(
        zip(split.node_key, split["split"])
    )

assert all(
    split_lookup[int(r.seed)].get(r.drug_node) == "validation"
    for r in df.itertuples(index=False)
)

assert all(
    (r.drug_node, r.gene_node) not in curated
    for r in df.itertuples(index=False)
)

# Preserve all previously ranked candidates.
# Higher top-10 agreement and RRF are preferred.
df = df.sort_values(
    [
        "model_votes_top10",
        "rrf_score",
        "consensus_position",
        "drug_node",
        "gene_node",
    ],
    ascending=[False, False, True, True, True],
    kind="stable"
)

# A fixed, global gene cap prevents any one gene
# from dominating the literature-review shortlist.
selected = []
used_drugs = set()
gene_counts = Counter()

for seed in SEEDS:
    pool = df[df.seed == seed]
    n = 0

    for _, row in pool.iterrows():
        drug = row["drug_node"]
        gene = row["gene_node"]

        if drug in used_drugs:
            continue

        if gene_counts[gene] >= MAX_PER_GENE:
            continue

        selected.append(row.to_dict())
        used_drugs.add(drug)
        gene_counts[gene] += 1
        n += 1

        if n == PER_SEED:
            break

    if n != PER_SEED:
        raise RuntimeError(
            f"Seed {seed}: selected only {n} of {PER_SEED}. "
            "Do not relax criteria automatically."
        )

result = pd.DataFrame(selected)
assert len(result) == 30
assert result.drug_node.nunique() == 30
assert result.gene_node.value_counts().max() <= 2

# Human-readable identifiers, using existing graph metadata.
nodes = pd.read_csv(
    "artifacts/graphs/clinpgx_string_reactome_ddi_v1/nodes.csv",
    dtype=str
)
names = dict(zip(nodes.node_key, nodes.display_name))

result.insert(
    0, "candidate_number",
    range(1, len(result) + 1)
)
result["drug_name"] = result.drug_node.map(names)
result["gene_name"] = result.gene_node.map(names)

result["validation_eligible_seeds"] = result.drug_node.map(
    lambda drug: ",".join(
        str(seed)
        for seed in SEEDS
        if split_lookup[seed].get(drug) == "validation"
    )
)

OUT.mkdir(parents=True)

path = OUT / "O4_Diversity_Constrained_30_Candidates.csv"
result.to_csv(path, index=False)

manifest = {
    "analysis": "Objective 4 diversity-constrained sensitivity analysis",
    "source": str(SOURCE / "O4_All_Seed_Top20_Candidates.csv"),
    "selection_rule": (
        "Six candidates per seed; distinct drugs globally; "
        "at most two candidates per gene globally; "
        "prioritise top-10 model agreement, RRF and "
        "consensus position; deterministic ID tie-break"
    ),
    "candidate_count": len(result),
    "distinct_genes": int(result.gene_node.nunique()),
    "distinct_drugs": int(result.drug_node.nunique()),
    "curated_pairs_excluded": len(curated),
    "literature_used_for_selection": False,
    "interpretation": (
        "Exploratory diversity-constrained sensitivity analysis, "
        "not a bias-corrected model or independent validation."
    ),
    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
}
(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== DIVERSITY-CONSTRAINED SHORTLIST ===")
print(result[[
    "candidate_number", "seed",
    "drug_name", "gene_name",
    "model_votes_top10", "rrf_score"
]].to_string(index=False))

print("\n=== GENE DISTRIBUTION ===")
print(result.gene_node.value_counts().to_string())

print("\nDistinct drugs:", result.drug_node.nunique())
print("Distinct genes:", result.gene_node.nunique())
print("Minimum model agreement:",
      result.model_votes_top10.min())
print("Saved:", path)
print("SHA256:", manifest["sha256"])
print("Original shortlist unchanged.")
