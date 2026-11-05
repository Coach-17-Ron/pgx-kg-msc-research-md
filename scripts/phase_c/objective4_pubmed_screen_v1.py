from pathlib import Path
import os, json, time, csv, hashlib
import urllib.parse, urllib.request, urllib.error
import xml.etree.ElementTree as ET
import pandas as pd

SRC = Path(
    "artifacts/phase_c/objective4_diversity_shortlist_v2/"
    "O4_Diversity_Constrained_30_Candidates.csv"
)
OUT = Path("artifacts/phase_c/objective4_pubmed_screen_v1")
OUT.mkdir(parents=True, exist_ok=True)

EMAIL = os.environ.get("NCBI_EMAIL", "").strip()
if "@" not in EMAIL or EMAIL.startswith("your_actual_"):
    raise SystemExit("Set a real NCBI_EMAIL environment variable first.")

# Gene symbols are used rather than long official gene names
# for PubMed searches. Verify mappings before final evidence grading.
SYMBOLS = {
    "ATP binding cassette subfamily B member 1": "ABCB1",
    "cytochrome P450 family 3 subfamily A member 4": "CYP3A4",
    "cytochrome P450 family 2 subfamily D member 6": "CYP2D6",
    "solute carrier organic anion transporter family member 1B1": "SLCO1B1",
    "adrenoceptor beta 2": "ADRB2",
    "cytochrome P450 family 2 subfamily C member 19": "CYP2C19",
    "cytochrome P450 family 2 subfamily C member 9": "CYP2C9",
    "potassium voltage-gated channel subfamily H member 2": "KCNH2",
    "thymidylate synthetase": "TYMS",
    "adrenoceptor beta 1": "ADRB1",
    "epidermal growth factor receptor": "EGFR",
    "G protein-coupled receptor kinase 4": "GRK4",
    "cytochrome P450 family 3 subfamily A member 5": "CYP3A5",
    "methylenetetrahydrofolate reductase": "MTHFR",
    "glucose-6-phosphate dehydrogenase": "G6PD",
    "major histocompatibility complex, class II, DQ beta 1": "HLA-DQB1",
    "angiotensin II receptor type 1": "AGTR1",
    "signal recognition particle 19": "SRP19",
    "nuclear receptor subfamily 1 group I member 2": "NR1I2",
    "adducin 1": "ADD1",
    "catechol-O-methyltransferase": "COMT",
}

df = pd.read_csv(SRC, dtype={"drug_node":str,"gene_node":str})
assert len(df) == 30
assert df[["drug_node","gene_node"]].drop_duplicates().shape[0] == 30
assert not df["drug_name"].isna().any()
assert not df["gene_name"].isna().any()
missing = sorted(set(df.gene_name) - set(SYMBOLS))
assert not missing, f"Unmapped gene names: {missing}"

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
last_request = 0.0

def fetch(endpoint, params):
    global last_request
    params = {
        **params,
        "tool": "PGxMScObjective4",
        "email": EMAIL,
    }
    url = BASE + endpoint + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        delay = max(0, 0.45 - (time.monotonic() - last_request))
        time.sleep(delay)
        last_request = time.monotonic()
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                return response.read()
        except (urllib.error.HTTPError,
                urllib.error.URLError, TimeoutError) as exc:
            if attempt == 4:
                raise RuntimeError(
                    f"NCBI request failed for {endpoint}: {exc}"
                ) from exc
            time.sleep(min(2 ** attempt, 15))

def text_of(element, path):
    target = element.find(path)
    if target is None:
        return ""
    return " ".join("".join(target.itertext()).split())

searches = []
all_pmids = set()

for r in df.itertuples(index=False):
    drug = str(r.drug_name).strip()
    symbol = SYMBOLS[str(r.gene_name)]
    gene_name = str(r.gene_name).strip()

    # Candidate-specific search, avoiding broad gene-only evidence.
    query = (
        f'"{drug}"[Title/Abstract] AND '
        f'("{symbol}"[Title/Abstract] OR '
        f'"{gene_name}"[Title/Abstract])'
    )

    result = ET.fromstring(fetch("esearch.fcgi", {
        "db": "pubmed",
        "term": query,
        "retmode": "xml",
        "retmax": "15",
        "sort": "relevance",
    }))

    ids = [
        x.text for x in result.findall("./IdList/Id")
        if x.text
    ]
    count = int(result.findtext("Count", default="0"))
    all_pmids.update(ids)

    searches.append({
        "candidate_number": int(r.candidate_number),
        "drug_name": drug,
        "gene_symbol": symbol,
        "gene_node": r.gene_node,
        "drug_node": r.drug_node,
        "search_query": query,
        "total_pubmed_matches": count,
        "retrieved_pmids": ";".join(ids),
        "search_status": "COMPLETED",
    })

    print(f"{int(r.candidate_number):02d}. "
          f"{drug}–{symbol}: {count} matches; "
          f"{len(ids)} retrieved", flush=True)

search_df = pd.DataFrame(searches)
search_df.to_csv(OUT / "O4_PubMed_Search_Log.csv", index=False)

# Retrieve article metadata/abstracts, batching to limit requests.
article_lookup = {}

ids = sorted(all_pmids, key=int)
for start in range(0, len(ids), 100):
    batch = ids[start:start+100]
    if not batch:
        continue

    xml = ET.fromstring(fetch("efetch.fcgi", {
        "db": "pubmed",
        "id": ",".join(batch),
        "rettype": "abstract",
        "retmode": "xml",
    }))

    for article in xml.findall(".//PubmedArticle"):
        pmid = text_of(article, ".//MedlineCitation/PMID")
        if not pmid:
            continue

        title = text_of(
            article, ".//Article/ArticleTitle"
        )

        abstract = " ".join(
            " ".join("".join(a.itertext()).split())
            for a in article.findall(".//Abstract/AbstractText")
        ).strip()

        journal = text_of(
            article, ".//Article/Journal/Title"
        )

        year = text_of(
            article, ".//Article/Journal/JournalIssue/"
                     "PubDate/Year"
        )
        if not year:
            year = text_of(
                article, ".//Article/Journal/JournalIssue/"
                         "PubDate/MedlineDate"
            )

        doi = ""
        for identifier in article.findall(
            ".//PubmedData/ArticleIdList/ArticleId"
        ):
            if identifier.attrib.get("IdType") == "doi":
                doi = identifier.text or ""
                break

        article_lookup[pmid] = {
            "PMID": pmid,
            "title": title,
            "abstract": abstract,
            "journal": journal,
            "publication_year": year,
            "DOI": doi,
            "pubmed_url":
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }

rows = []
for search in searches:
    for pmid in filter(None, search["retrieved_pmids"].split(";")):
        record = article_lookup.get(pmid)
        if record is None:
            continue
        rows.append({
            "candidate_number": search["candidate_number"],
            "drug_name": search["drug_name"],
            "gene_symbol": search["gene_symbol"],
            **record,
            "relevance_decision": "NOT_SCREENED",
            "evidence_category": "NOT_ASSESSED",
            "drug_specific_evidence": "",
            "phenotype_or_outcome": "",
            "study_design": "",
            "conflicting_findings": "",
            "reviewer_notes": "",
        })

papers = pd.DataFrame(rows)
papers.to_csv(
    OUT / "O4_PubMed_Articles_For_Manual_Screening.csv",
    index=False,
)

summary = search_df[[
    "candidate_number", "drug_name",
    "gene_symbol", "total_pubmed_matches"
]].copy()

summary["evidence_status"] = "AWAITING_MANUAL_ASSESSMENT"
summary.to_csv(
    OUT / "O4_Candidate_Literature_Summary.csv",
    index=False,
)

manifest = {
    "analysis": "Objective 4 PubMed reproducible screening",
    "shortlist_sha256": hashlib.sha256(
        SRC.read_bytes()
    ).hexdigest(),
    "queries_completed": len(searches),
    "unique_pmids_retrieved": len(article_lookup),
    "candidate_article_records": len(papers),
    "retrieval_limit_per_candidate": 15,
    "evidence_grading": "NOT_YET_PERFORMED",
    "warning": (
        "A PubMed match is not confirmation of a "
        "pharmacogenomic association. No matches do not "
        "establish absence of evidence."
    )
}
(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== PUBMED RETRIEVAL COMPLETE ===")
print("Candidates searched:", len(searches))
print("Unique publications retrieved:", len(article_lookup))
print("Candidate–publication records:", len(papers))
print("Output directory:", OUT)
print("No literature evidence grades assigned automatically.")
