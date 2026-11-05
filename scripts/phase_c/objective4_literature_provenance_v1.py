from pathlib import Path
from collections import defaultdict
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd
import re
import json
import hashlib

ROOT = Path("artifacts/phase_c")
PUB = ROOT / "objective4_pubmed_screen_v1"
SELECT = ROOT / "objective4_diversity_shortlist_v2"
OUT = ROOT / "objective4_literature_provenance_v1"
SEEDS = [17, 29, 43, 71, 101]

if OUT.exists():
    raise FileExistsError(
        f"Output exists; refusing to overwrite: {OUT}"
    )

articles = pd.read_csv(
    PUB / "O4_PubMed_Articles_For_Manual_Screening.csv",
    dtype=str, keep_default_na=False
)
searches = pd.read_csv(
    PUB / "O4_PubMed_Search_Log.csv",
    dtype=str, keep_default_na=False
)
shortlist = pd.read_csv(
    SELECT / "O4_Diversity_Constrained_30_Candidates.csv",
    dtype=str, keep_default_na=False
)

assert len(shortlist) == 30
assert len(articles) == 130
assert shortlist.candidate_number.is_unique

required = {
    "candidate_number", "PMID", "title", "abstract"
}
assert required.issubset(articles.columns)

pmid_pattern = re.compile(r"(?<!\d)\d{6,9}(?!\d)")

def extract_pmids(value):
    return set(pmid_pattern.findall(str(value)))

# -----------------------------------------------------
# 1. Read the training graph of each relevant seed.
# -----------------------------------------------------

graph_pmids = {}
gene_pmids = {}
graph_counts = []

for seed in SEEDS:
    path = Path(
        "artifacts/split_graphs/"
        "v5_cold_drug_targetmasked_v1/"
        f"seed_{seed}/training_message_passing_edges.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    edges = pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

    needed = {
        "node_a", "node_b",
        "source_database", "PMIDs"
    }
    assert needed.issubset(edges.columns), (
        path, list(edges.columns)
    )

    # Only ClinPGx publication identifiers.
    clin = edges.loc[
        edges.source_database.eq("ClinPGx")
    ]

    all_ids = set()
    per_gene = defaultdict(set)
    edges_with_pmids = 0

    for row in clin.itertuples(index=False):
        ids = extract_pmids(row.PMIDs)
        if not ids:
            continue

        edges_with_pmids += 1
        all_ids.update(ids)

        for node in (row.node_a, row.node_b):
            if str(node).startswith("Gene:"):
                per_gene[node].update(ids)

    graph_pmids[seed] = all_ids
    gene_pmids[seed] = per_gene

    graph_counts.append({
        "seed": seed,
        "clinpgx_edges": len(clin),
        "edges_with_pmids": edges_with_pmids,
        "unique_clinpgx_pmids": len(all_ids),
    })

    print(
        f"Seed {seed}: {len(clin)} ClinPGx edges; "
        f"{len(all_ids)} distinct retained PMIDs",
        flush=True
    )

# -----------------------------------------------------
# 2. Audit each retrieved publication.
# -----------------------------------------------------

case_lookup = shortlist.set_index(
    "candidate_number"
).to_dict(orient="index")

rows = []

for article in articles.to_dict(orient="records"):
    candidate_id = article["candidate_number"]
    case = case_lookup[candidate_id]

    seed = int(case["seed"])
    gene = case["gene_node"]
    pmid = str(article["PMID"]).strip()

    if not pmid.isdigit():
        raise ValueError(
            f"Invalid PMID for candidate {candidate_id}: {pmid}"
        )

    title = article["title"]
    abstract = article["abstract"]
    combined_text = (title + " " + abstract).lower()

    # Screening flags only, NOT evidence classifications.
    human_terms = (
        "patients", "subjects", "volunteers",
        "clinical trial", "cohort", "participants"
    )
    genetic_terms = (
        "genotype", "polymorphism", "variant",
        "allele", "pharmacogenetic", "snp"
    )
    functional_terms = (
        "in vitro", "microsomes", "recombinant",
        "inhibition", "transport assay",
        "metabolized", "metabolised"
    )
    null_terms = (
        "no significant", "not associated",
        "no association", "no effect",
        "did not affect"
    )

    in_graph = pmid in graph_pmids[seed]
    near_gene = pmid in gene_pmids[seed].get(
        gene, set()
    )

    rows.append({
        "candidate_number": candidate_id,
        "seed": seed,
        "drug_name": case["drug_name"],
        "gene_name": case["gene_name"],
        "drug_node": case["drug_node"],
        "gene_node": gene,
        "PMID": pmid,
        "publication_year": article.get(
            "publication_year", ""
        ),
        "title": title,
        "abstract": abstract,
        "pubmed_url": article.get(
            "pubmed_url",
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        ),
        "in_seed_training_clinpgx_pmids": in_graph,
        "in_seed_training_gene_incident_pmids": near_gene,
        "human_study_keyword_flag": any(
            x in combined_text for x in human_terms
        ),
        "genetic_keyword_flag": any(
            x in combined_text for x in genetic_terms
        ),
        "functional_keyword_flag": any(
            x in combined_text for x in functional_terms
        ),
        "null_result_keyword_flag": any(
            x in combined_text for x in null_terms
        ),
        # Review fields must be completed from the papers.
        "relevance": "NOT_REVIEWED",
        "study_design": "",
        "evidence_type": "NOT_ASSESSED",
        "association_finding": "NOT_ASSESSED",
        "phenotype_or_mechanism": "",
        "drug_specific": "",
        "human_genotype_response_evidence": "",
        "reviewer_notes": "",
        "full_text_needed": "",
    })

audit = pd.DataFrame(rows)

# Put possibly informative articles first.
audit = audit.sort_values(
    [
        "candidate_number",
        "genetic_keyword_flag",
        "human_study_keyword_flag",
        "functional_keyword_flag",
        "publication_year",
    ],
    ascending=[True, False, False, False, False],
    kind="stable"
)

# -----------------------------------------------------
# 3. Produce 30-pair screening summary.
# -----------------------------------------------------

summary_rows = []

for case in shortlist.to_dict(orient="records"):
    cid = case["candidate_number"]
    matches = searches.loc[
        searches.candidate_number.eq(cid)
    ]

    assert len(matches) == 1, cid

    search = matches.iloc[0]
    subset = audit.loc[
        audit.candidate_number.eq(cid)
    ]

    found = int(search["total_pubmed_matches"])
    retrieved = len(subset)

    summary_rows.append({
        "candidate_number": cid,
        "seed": case["seed"],
        "drug_name": case["drug_name"],
        "gene_name": case["gene_name"],
        "drug_node": case["drug_node"],
        "gene_node": case["gene_node"],
        "model_votes_top10": case["model_votes_top10"],
        "rrf_score": case["rrf_score"],
        "pubmed_total_matches": found,
        "retrieved_articles": retrieved,
        "retrieval_cap_reached": found > retrieved,
        "retrieved_pmids_in_training_graph": int(
            subset.in_seed_training_clinpgx_pmids.sum()
        ),
        "retrieved_pmids_incident_to_gene": int(
            subset.in_seed_training_gene_incident_pmids.sum()
        ),
        "evidence_assessment": "PENDING_MANUAL_REVIEW",
        "synonym_search_needed": found == 0,
        "additional_retrieval_needed": found > retrieved,
    })

summary = pd.DataFrame(summary_rows)

# -----------------------------------------------------
# 4. Preserve outputs and provenance.
# -----------------------------------------------------

OUT.mkdir(parents=True)

audit_path = OUT / "O4_Publication_Screening_Worksheet.csv"
summary_path = OUT / "O4_30_Candidate_Evidence_Queue.csv"

audit.to_csv(audit_path, index=False)
summary.to_csv(summary_path, index=False)

pd.DataFrame(graph_counts).to_csv(
    OUT / "O4_Training_Graph_PMID_Inventory.csv",
    index=False
)

manifest = {
    "analysis": "Objective 4 literature and graph provenance",
    "selected_candidates": len(summary),
    "publication_records": len(audit),
    "distinct_pmids": int(audit.PMID.nunique()),
    "training_graph_scope": (
        "Seed-specific retained ClinPGx "
        "training message-passing edges"
    ),
    "publication_overlap_limitations": (
        "A PMID match indicates publication reuse or overlap, "
        "not necessarily identical drug-gene evidence. "
        "A missing match does not prove independence from "
        "all underlying graph sources."
    ),
    "screening_limitations": (
        "Keyword flags are not evidence grades. "
        "Manual review and targeted synonym searches remain."
    ),
    "shortlist_sha256": hashlib.sha256(
        (SELECT /
         "O4_Diversity_Constrained_30_Candidates.csv"
        ).read_bytes()
    ).hexdigest()
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

zip_path = Path("Objective4_Provenance_Review_v1.zip")

with ZipFile(zip_path, "w", ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            z.write(p, arcname=p.name)

print("\n=== OBJECTIVE 4 PROVENANCE SUMMARY ===")
print("Candidate pairs:", len(summary))
print("Publication records:", len(audit))
print("Unique PMIDs:", audit.PMID.nunique())

print(
    "Publication records with PMID in seed training graph:",
    int(audit.in_seed_training_clinpgx_pmids.sum())
)

print(
    "Publication records with PMID on incident gene edges:",
    int(audit.in_seed_training_gene_incident_pmids.sum())
)

print(
    "Candidates needing synonym searches:",
    int(summary.synonym_search_needed.sum())
)

print(
    "Candidates needing additional PubMed retrieval:",
    int(summary.additional_retrieval_needed.sum())
)

print("\n=== CANDIDATE SUMMARY ===")
print(
    summary[
        [
            "candidate_number",
            "drug_name",
            "pubmed_total_matches",
            "retrieved_articles",
            "retrieved_pmids_in_training_graph"
        ]
    ].to_string(index=False)
)

print("\nSaved:", zip_path.resolve())
print("SUCCESS: No training, model inference or test evaluation.")
