from pathlib import Path
from collections import defaultdict
import pandas as pd
import re
import json

ROOT = Path("artifacts/phase_c")
PUB = ROOT / "objective4_pubmed_expansion_v2"
SELECT = ROOT / "objective4_diversity_shortlist_v2"
OUT = ROOT / "objective4_expanded_overlap_v3"

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

articles = pd.read_csv(
    PUB / "O4_Combined_Publication_Review.csv",
    dtype=str, keep_default_na=False
)

shortlist = pd.read_csv(
    SELECT / "O4_Diversity_Constrained_30_Candidates.csv",
    dtype=str, keep_default_na=False
)

assert len(articles) == 341
assert len(shortlist) == 30
assert shortlist.candidate_number.is_unique
assert not articles.duplicated(
    ["candidate_number", "PMID"]
).any()

cases = shortlist.set_index("candidate_number")

pattern = re.compile(r"(?<!\d)\d{6,9}(?!\d)")

def extract_pmids(value):
    return set(pattern.findall(str(value)))

seed_graph_pmids = {}
seed_gene_pmids = {}

for seed in [17, 29, 43, 71, 101]:
    path = Path(
        "artifacts/split_graphs/"
        "v5_cold_drug_targetmasked_v1/"
        f"seed_{seed}/training_message_passing_edges.csv"
    )

    edges = pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

    clin = edges.loc[
        edges.source_database.eq("ClinPGx")
    ]

    all_pmids = set()
    gene_pmids = defaultdict(set)

    for row in clin.itertuples(index=False):
        pmids = extract_pmids(row.PMIDs)

        all_pmids.update(pmids)

        for node in (row.node_a, row.node_b):
            if node.startswith("Gene:"):
                gene_pmids[node].update(pmids)

    seed_graph_pmids[seed] = all_pmids
    seed_gene_pmids[seed] = gene_pmids

    print(
        f"Seed {seed}: {len(all_pmids)} unique "
        "retained ClinPGx PMIDs",
        flush=True
    )

rows = []

for record in articles.to_dict("records"):
    cid = record["candidate_number"]

    case = cases.loc[cid]
    seed = int(case["seed"])
    gene_node = case["gene_node"]
    pmid = record["PMID"]

    rows.append({
        "candidate_number": cid,
        "seed": seed,
        "drug_name": case["drug_name"],
        "gene_name": case["gene_name"],
        "drug_node": case["drug_node"],
        "gene_node": gene_node,
        "PMID": pmid,
        "title": record["title"],
        "pubmed_url": record["pubmed_url"],
        "in_training_clinpgx_graph":
            pmid in seed_graph_pmids[seed],
        "on_training_gene_incident_edges":
            pmid in seed_gene_pmids[seed].get(
                gene_node, set()
            )
    })

audit = pd.DataFrame(rows)

assert len(audit) == 341

OUT.mkdir(parents=True)

audit.to_csv(
    OUT / "O4_All_341_Publication_Overlap.csv",
    index=False
)

summary = audit.groupby(
    ["candidate_number", "drug_name", "gene_name"],
    as_index=False
).agg(
    retrieved_publications=("PMID", "size"),
    pmids_in_training_graph=(
        "in_training_clinpgx_graph", "sum"
    ),
    pmids_on_gene_edges=(
        "on_training_gene_incident_edges", "sum"
    )
)

summary.to_csv(
    OUT / "O4_30_Candidate_Overlap_Summary.csv",
    index=False
)

print("\n=== FINAL EXPANDED PUBLICATION OVERLAP ===")
print("Publications assessed:", len(audit))
print("Unique PMIDs:", audit.PMID.nunique())
print(
    "Records overlapping training ClinPGx:",
    int(audit.in_training_clinpgx_graph.sum())
)
print(
    "Records overlapping gene-incident evidence:",
    int(audit.on_training_gene_incident_edges.sum())
)

print("\n=== CANDIDATES WITH OVERLAP ===")
print(
    summary.loc[
        summary.pmids_in_training_graph.gt(0)
    ].to_string(index=False)
)

print("\nSaved:", OUT)
print("SUCCESS: No model training or test labels accessed.")
