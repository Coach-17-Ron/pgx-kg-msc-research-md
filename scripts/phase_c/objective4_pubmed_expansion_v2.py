from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime, timezone
import urllib.request
import urllib.parse
import urllib.error
import xml.etree.ElementTree as ET
import pandas as pd
import hashlib
import json
import time
import os

ROOT = Path("artifacts/phase_c")
PUB = ROOT / "objective4_pubmed_screen_v1"
OUT = ROOT / "objective4_pubmed_expansion_v2"

if OUT.exists():
    raise FileExistsError(f"Output already exists: {OUT}")

email = os.environ.get("NCBI_EMAIL", "").strip()

if "@" not in email or email.startswith("your_actual_"):
    raise SystemExit(
        "Set your real email first: export NCBI_EMAIL='your@email'"
    )

original_log = pd.read_csv(
    PUB / "O4_PubMed_Search_Log.csv",
    dtype=str, keep_default_na=False
)

original_articles = pd.read_csv(
    PUB / "O4_PubMed_Articles_For_Manual_Screening.csv",
    dtype=str, keep_default_na=False
)

assert len(original_log) == 30
assert len(original_articles) == 130
assert original_log.candidate_number.is_unique

# Common pharmacogenomic aliases; used for search
# expansion, not for asserting biological equivalence
# of drug-specific findings.
GENE_ALIASES = {
    "ABCB1": ["MDR1", "P-glycoprotein", "P-gp"],
    "ADRB1": ["beta1 adrenergic receptor", "beta-1 adrenoceptor"],
    "ADRB2": ["beta2 adrenergic receptor", "beta-2 adrenoceptor"],
    "CYP3A5": ["cytochrome P450 3A5"],
    "KCNH2": ["hERG", "HERG", "Kv11.1"],
    "HLA-DQB1": ["HLA DQB1", "HLA-DQ"],
    "NR1I2": ["PXR", "pregnane X receptor"],
    "SRP19": ["signal recognition particle 19"],
    "ADD1": ["alpha-adducin", "adducin"],
    "G6PD": ["glucose-6-phosphate dehydrogenase"],
    "COMT": ["catechol-O-methyltransferase"],
    "MTHFR": ["methylenetetrahydrofolate reductase"],
    "SLCO1B1": ["OATP1B1", "OATP-C"],
}

DRUG_ALIASES = {
    "acetylcysteine": ["N-acetylcysteine", "NAC"],
    "torasemide": ["torsemide"],
    "epinephrine": ["adrenaline"],
    "isoproterenol": ["isoprenaline"],
    "mifepristone": ["RU-486", "RU486"],
}

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
last_call = 0.0

def request(endpoint, params):
    global last_call

    params = {
        **params,
        "email": email,
        "tool": "MScPGxObjective4Expansion",
    }

    url = BASE + endpoint + "?" + urllib.parse.urlencode(params)

    for attempt in range(5):
        delay = max(0, 0.45 - (time.monotonic() - last_call))
        time.sleep(delay)
        last_call = time.monotonic()

        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                return response.read()

        except (urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError) as exc:

            if attempt == 4:
                raise RuntimeError(
                    f"NCBI request failed: {endpoint}: {exc}"
                ) from exc

            time.sleep(min(2 ** attempt, 15))

def xml_text(parent, path):
    element = parent.find(path)
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())

def field_or(items):
    return "(" + " OR ".join(
        f'"{x}"[Title/Abstract]'
        for x in dict.fromkeys(items)
    ) + ")"

def make_alias_query(drug, symbol):
    drug_terms = [drug] + DRUG_ALIASES.get(
        drug.lower(), []
    )
    gene_terms = [symbol] + GENE_ALIASES.get(
        symbol.upper(), []
    )

    return field_or(drug_terms) + " AND " + field_or(gene_terms)

search_rows = []
retrieved = {}

print("=== TARGETED PUBMED SEARCH EXPANSION ===", flush=True)

for record in original_log.to_dict("records"):
    cid = record["candidate_number"]
    drug = record["drug_name"]
    gene = record["gene_symbol"]

    total = int(record["total_pubmed_matches"])

    old_pmids = set(
        str(record["retrieved_pmids"]).split(";")
    ) - {""}

    if total == 0:
        search_type = "ALIAS_EXPANSION"
        query = make_alias_query(drug, gene)
        limit = 40

    elif total > len(old_pmids):
        search_type = "EXPANDED_ORIGINAL_QUERY"
        query = record["search_query"]
        limit = 60

    else:
        continue

    root = ET.fromstring(
        request("esearch.fcgi", {
            "db": "pubmed",
            "term": query,
            "retmode": "xml",
            "retmax": str(limit),
            "sort": "relevance",
        })
    )

    count = int(root.findtext("Count", "0"))

    ids = [
        item.text
        for item in root.findall("./IdList/Id")
        if item.text
    ]

    new_ids = [
        pmid for pmid in ids if pmid not in old_pmids
    ]

    search_rows.append({
        "candidate_number": cid,
        "drug_name": drug,
        "gene_symbol": gene,
        "search_type": search_type,
        "search_query": query,
        "total_pubmed_matches": count,
        "retrieval_limit": limit,
        "retrieved_pmids": ";".join(ids),
        "additional_pmids": ";".join(new_ids),
        "additional_count": len(new_ids),
        "retrieval_incomplete": count > len(ids),
    })

    for pmid in new_ids:
        retrieved.setdefault(pmid, set()).add(cid)

    print(
        f"{cid}. {drug}-{gene}: "
        f"{search_type}; "
        f"{count} matches; "
        f"{len(new_ids)} additional PMIDs",
        flush=True
    )

# Fetch all newly discovered PMIDs.
articles = {}
pmids = sorted(retrieved, key=int)

for start in range(0, len(pmids), 100):
    batch = pmids[start:start + 100]

    root = ET.fromstring(
        request("efetch.fcgi", {
            "db": "pubmed",
            "id": ",".join(batch),
            "retmode": "xml",
        })
    )

    for publication in root.findall(".//PubmedArticle"):
        pmid = xml_text(
            publication, ".//MedlineCitation/PMID"
        )

        if not pmid:
            continue

        abstract_sections = [
            " ".join("".join(x.itertext()).split())
            for x in publication.findall(
                ".//Article/Abstract/AbstractText"
            )
        ]

        doi = ""
        for identifier in publication.findall(
            ".//PubmedData/ArticleIdList/ArticleId"
        ):
            if identifier.attrib.get("IdType") == "doi":
                doi = identifier.text or ""

        year = xml_text(
            publication,
            ".//Article/Journal/JournalIssue/PubDate/Year"
        )

        if not year:
            year = xml_text(
                publication,
                ".//Article/Journal/JournalIssue/PubDate/MedlineDate"
            )

        articles[pmid] = {
            "PMID": pmid,
            "title": xml_text(
                publication, ".//Article/ArticleTitle"
            ),
            "abstract": " ".join(abstract_sections),
            "journal": xml_text(
                publication, ".//Article/Journal/Title"
            ),
            "publication_year": year,
            "DOI": doi,
            "pubmed_url":
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }

# Keep candidate-specific publication records.
additional_rows = []

for search in search_rows:
    cid = search["candidate_number"]

    for pmid in filter(
        None, search["additional_pmids"].split(";")
    ):
        if pmid not in articles:
            continue

        additional_rows.append({
            "candidate_number": cid,
            "drug_name": search["drug_name"],
            "gene_symbol": search["gene_symbol"],
            **articles[pmid],
            "search_type": search["search_type"],
            "evidence_status": "NOT_SCREENED",
            "evidence_category": "NOT_ASSESSED",
            "reviewer_notes": "",
        })

additional = pd.DataFrame(additional_rows)

# Combine with original records, retaining provenance.
original = original_articles.copy()
original["search_type"] = "INITIAL_DIRECT_QUERY"

combined = pd.concat(
    [original, additional],
    ignore_index=True,
    sort=False
)

combined = combined.drop_duplicates(
    ["candidate_number", "PMID"]
)

assert not combined.duplicated(
    ["candidate_number", "PMID"]
).any()

# Save complete outputs.
OUT.mkdir(parents=True)

search_df = pd.DataFrame(search_rows)

search_df.to_csv(
    OUT / "O4_Expanded_Search_Log.csv",
    index=False
)

additional.to_csv(
    OUT / "O4_Newly_Retrieved_Publications.csv",
    index=False
)

combined.to_csv(
    OUT / "O4_Combined_Publication_Review.csv",
    index=False
)

manifest = {
    "analysis": "Objective 4 targeted PubMed expansion",
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "original_candidate_count": 30,
    "expansion_searches": len(search_rows),
    "additional_candidate_publication_records": len(additional),
    "combined_candidate_publication_records": len(combined),
    "combined_unique_pmids": int(combined.PMID.nunique()),
    "original_publication_records": len(original),
    "candidate_selection_changed": False,
    "evidence_grading_completed": False,
    "note": (
        "Alias searches may retrieve false positives. "
        "Missing abstracts require full-text screening. "
        "Unretrieved results remain unassessed. "
        "Evidence grades must be assigned manually."
    ),
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

zip_path = Path("Objective4_PubMed_Expanded_v2.zip")

with ZipFile(zip_path, "w", ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, arcname=p.name)

print("\n=== FINAL PUBMED EXPANSION SUMMARY ===")
print("Expansion searches:", len(search_rows))
print("New candidate-publication records:", len(additional))
print("Combined candidate-publication records:", len(combined))
print("Combined unique PMIDs:", combined.PMID.nunique())
print(
    "Searches still exceeding retrieval limits:",
    int(search_df.retrieval_incomplete.sum())
)
print("ZIP:", zip_path.resolve())
print("SUCCESS: Original shortlist and checkpoints unchanged.")
