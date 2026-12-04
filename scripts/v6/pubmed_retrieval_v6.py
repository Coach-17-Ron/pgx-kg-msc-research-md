"""Reproducible PubMed retrieval for Objective 4.

v5 searched with retmax=15 and sort=relevance. Midazolam-CYP2C19
matched 372 papers and 62 were screened; omeprazole-CYP2C9
matched 291 and 61 were screened. Per-pair record counts
measured the retrieval cap, not the evidence. PubMed's relevance
ranking is proprietary and changes, so that search cannot be
re-run.

This uses a deterministic sort, pagination to a stated cap, MeSH
terms alongside title and abstract, fuller aliases, and records
the total match count beside the retrieved count. Publication
years are captured so evidence postdating the ClinPGx snapshot
can be separated from evidence that could have entered the
training graph. Resumable: a pair whose JSON exists is skipped.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

SNAPSHOT = "2026/08/04"

GENE_ALIASES = {
    "ABCB1": ["MDR1", "P-glycoprotein", "P-gp"],
    "ABCC2": ["MRP2"],
    "ABCG2": ["BCRP"],
    "ADD1": ["alpha-adducin", "adducin"],
    "ADRB1": ["beta1 adrenergic receptor",
              "beta-1 adrenoceptor"],
    "ADRB2": ["beta2 adrenergic receptor",
              "beta-2 adrenoceptor"],
    "AGTR1": ["angiotensin II type 1 receptor", "AT1 receptor"],
    "COMT": ["catechol-O-methyltransferase"],
    "CYP1A2": ["cytochrome P450 1A2"],
    "CYP2B6": ["cytochrome P450 2B6"],
    "CYP2C9": ["cytochrome P450 2C9"],
    "CYP2C19": ["cytochrome P450 2C19",
                "S-mephenytoin hydroxylase"],
    "CYP2D6": ["cytochrome P450 2D6", "debrisoquine hydroxylase"],
    "CYP3A4": ["cytochrome P450 3A4"],
    "CYP3A5": ["cytochrome P450 3A5"],
    "EGFR": ["HER1", "ErbB1", "epidermal growth factor receptor"],
    "G6PD": ["glucose-6-phosphate dehydrogenase"],
    "GRK4": ["G protein-coupled receptor kinase 4"],
    "HLA-DQB1": ["HLA DQB1", "HLA-DQ"],
    "HLA-DRB1": ["HLA DRB1", "HLA-DR"],
    "KCNH2": ["hERG", "HERG", "Kv11.1"],
    "MTHFR": ["methylenetetrahydrofolate reductase"],
    "NR1I2": ["PXR", "pregnane X receptor"],
    "SLCO1B1": ["OATP1B1", "OATP-C"],
    "SRP19": ["signal recognition particle 19"],
    "TYMS": ["thymidylate synthase", "thymidylate synthetase"],
}

# Congeners and class terms. chlorothiazide-ADD1 returned
# zero records under both v5 and v6 even though alpha-adducin
# and thiazide response is an established association: the
# literature is indexed under hydrochlorothiazide. A query for
# one agent in a class can miss the class's evidence base
# entirely, so the near neighbours are named explicitly.
DRUG_ALIASES = {
    "chlorothiazide": [
        "hydrochlorothiazide", "thiazide diuretic",
        "benzothiadiazine",
    ],

    "acetylcysteine": ["N-acetylcysteine", "NAC"],
    "epinephrine": ["adrenaline"],
    "isoproterenol": ["isoprenaline"],
    "mifepristone": ["RU-486", "RU486"],
    "torasemide": ["torsemide"],
}


class Entrez:
    """Minimal E-utilities client with a shared rate limit."""

    def __init__(self, email, api_key, tool="MScPGxV6"):
        self.email = email
        self.api_key = api_key
        self.tool = tool
        self.interval = 0.11 if api_key else 0.35
        self.last = 0.0
        self.calls = 0

    def get(self, endpoint, params):
        payload = {
            **params,
            "tool": self.tool,
            **({"email": self.email} if self.email else {}),
            **({"api_key": self.api_key} if self.api_key else {}),
        }
        url = (
            BASE + endpoint + "?"
            + urllib.parse.urlencode(payload)
        )

        for attempt in range(5):
            wait = self.interval - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.calls += 1
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return r.read()
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
            ) as exc:
                if attempt == 4:
                    raise RuntimeError(
                        f"{endpoint} failed: {exc}"
                    ) from exc
                time.sleep(min(2 ** attempt, 20))
        raise RuntimeError("unreachable")


def field_or(terms, field):
    unique = list(dict.fromkeys(terms))
    return (
        "("
        + " OR ".join(f'"{t}"[{field}]' for t in unique)
        + ")"
    )


def harvest_gene_terms(client, genes, mapping_path, cache_path):
    """Gene synonyms from NCBI Gene, fetched by identifier.

    Resolving a symbol by free-text search is unsafe: a db=mesh
    search for KIT returns Interstitial Cells of Cajal, Stem Cell
    Factor and Medicine Chests. The ClinPGx mapping already holds
    an NCBI Gene ID per gene, so the record is fetched by that ID
    and its curated synonyms read off, with no name matching.

    Terms under four characters go (NT5C2 lists GMP, CACNA1C lists
    TS), and so does any synonym that is the official symbol of a
    different gene in the candidate set (SLC6A4 lists HTT, which
    is huntingtin). The surviving table is written out, so what
    was searched is auditable.
    """
    mapping = pd.read_csv(
        mapping_path, dtype=str, keep_default_na=False
    )
    own_symbols = {
        s.strip().upper() for s in mapping["Symbol"] if s.strip()
    }
    ids = {
        row["Symbol"].strip(): row["NCBI Gene ID"].strip()
        for _, row in mapping.iterrows()
        if row["Symbol"].strip() in genes
        and row["NCBI Gene ID"].strip()
    }

    def keep(term, gene):
        term = term.strip()
        if len(term) < 4:
            return False
        upper = term.upper()
        if upper == gene.upper():
            return False
        return upper not in own_symbols

    harvested, rows = {}, []
    wanted = [g for g in genes if g in ids]
    for start in range(0, len(wanted), 50):
        chunk = wanted[start: start + 50]
        payload = json.loads(client.get("esummary.fcgi", {
            "db": "gene",
            "retmode": "json",
            "id": ",".join(ids[g] for g in chunk),
        }))["result"]
        for gene in chunk:
            record = payload.get(ids[gene], {})
            specific = [
                t.strip() for t in
                record.get("otheraliases", "").split(",")
                if keep(t, gene)
            ]
            broad = [
                t.strip() for t in
                record.get("otherdesignations", "").split("|")
                if keep(t, gene)
            ]
            description = record.get("description", "")
            if keep(description, gene):
                broad.append(description.strip())
            harvested[gene] = (specific, broad)
            for tier, terms in (("specific", specific),
                                ("broad", broad)):
                for term in terms:
                    rows.append({
                        "gene_symbol": gene,
                        "ncbi_gene_id": ids[gene],
                        "tier": tier,
                        "term": term,
                    })

    unresolved = [g for g in genes if g not in harvested]
    for gene in unresolved:
        harvested[gene] = ([], [])
        rows.append({
            "gene_symbol": gene,
            "ncbi_gene_id": ids.get(gene, ""),
            "tier": "unresolved",
            "term": "",
        })

    cache = Path(cache_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cache, index=False)
    print(f"gene terms {len(rows)} rows -> {cache}")
    if unresolved:
        print(f"  unresolved: {', '.join(unresolved)}")
    return harvested


def build_query(drug, gene, terms=None):
    """Drug in title/abstract; the gene clause in two tiers.

    "specific" is the symbol plus short curated synonyms -- COX-2
    for PTGS2, SERT for SLC6A4 -- which name the gene and little
    else. "union" adds the full protein designations, which
    recover genes the literature never calls by symbol but can
    also match parent terms: BCHE's designation "cholinesterase"
    matches papers about the inhibitors used to reverse a
    neuromuscular block. Both are searched and the counts
    reported apart, and each record carries the tier that found
    it, so a COX-2 hit is never mistaken for a cholinesterase hit.

    "{gene}"[MeSH Terms] is gone. Gene symbols are not MeSH
    headings. PubMed reported "PTGS2"[MeSH Terms] -- and even
    "KIT"[MeSH Terms] -- as quoted phrases not found, so that
    clause matched nothing in any run and every record retrieved
    came from the title/abstract clause alone.
    """
    drug_clause = field_or(
        [drug] + DRUG_ALIASES.get(drug.lower(), []),
        "Title/Abstract",
    )
    extra_specific, extra_broad = terms or ([], [])
    specific_terms = (
        [gene] + GENE_ALIASES.get(gene.upper(), [])
        + list(extra_specific)
    )
    specific = (
        f"{drug_clause} AND "
        f"{field_or(specific_terms, 'Title/Abstract')}"
    )
    if extra_broad:
        union = (
            f"{drug_clause} AND "
            + field_or(
                specific_terms + list(extra_broad),
                "Title/Abstract",
            )
        )
    else:
        union = specific
    return {"specific": specific, "union": union}


def search(client, query, cap, page):
    """Every PMID up to cap, in a deterministic order."""
    pmids, total, warnings = [], None, []
    start = 0

    while True:
        root = ET.fromstring(client.get("esearch.fcgi", {
            "db": "pubmed",
            "term": query,
            "retmode": "xml",
            "retstart": str(start),
            "retmax": str(page),
            "sort": "pub_date",
        }))
        if total is None:
            total = int(root.findtext("Count", default="0"))
            # A malformed term and an unstudied pair both return
            # zero. PubMed says which it was, in WarningList, and
            # v5 threw that away: "PTGS2"[MeSH Terms] came back as
            # a quoted phrase not found and was recorded as an
            # absence of literature.
            for tag in ("QuotedPhraseNotFound", "PhraseIgnored",
                        "OutputMessage"):
                for node in root.findall(f"./WarningList/{tag}"):
                    if node.text:
                        warnings.append(f"{tag}: {node.text}")
            for node in root.findall("./ErrorList/*"):
                if node.text:
                    warnings.append(f"Error/{node.tag}: {node.text}")
        found = [
            x.text for x in root.findall("./IdList/Id") if x.text
        ]
        pmids.extend(found)
        start += page
        if not found or len(pmids) >= min(cap, total):
            break

    return pmids[:cap], total, warnings


def text_of(element):
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def fetch(client, pmids, batch):
    """Title, abstract, journal and date for each PMID."""
    records = {}
    for start in range(0, len(pmids), batch):
        chunk = pmids[start: start + batch]
        root = ET.fromstring(client.get("efetch.fcgi", {
            "db": "pubmed",
            "id": ",".join(chunk),
            "retmode": "xml",
        }))
        for article in root.findall(".//PubmedArticle"):
            pmid = text_of(article.find(".//PMID"))
            if not pmid:
                continue
            date = article.find(".//PubDate")
            year = text_of(
                date.find("Year")
            ) if date is not None else ""
            records[pmid] = {
                "PMID": pmid,
                "title": text_of(
                    article.find(".//ArticleTitle")
                ),
                "abstract": text_of(
                    article.find(".//Abstract")
                ),
                "journal": text_of(
                    article.find(".//Journal/Title")
                ),
                "year": year,
                "mesh_terms": "; ".join(
                    text_of(t)
                    for t in article.findall(
                        ".//MeshHeading/DescriptorName"
                    )
                ),
            }
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument(
        "--out", default="reports/v6/objective4/retrieval"
    )
    parser.add_argument("--cap", type=int, default=400)
    parser.add_argument(
        "--gene-map",
        default="data/processed/gene_mapping/"
                "clinpgx_gene_identifier_candidates.csv",
    )
    parser.add_argument("--page", type=int, default=200)
    parser.add_argument("--batch", type=int, default=100)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pairs, dtype=str)
    for column in ("drug_name", "gene_symbol"):
        if column not in pairs.columns:
            raise SystemExit(
                f"{args.pairs} needs a {column} column"
            )
    pairs = pairs.drop_duplicates(
        ["drug_name", "gene_symbol"]
    ).reset_index(drop=True)

    out_dir = Path(args.out)
    (out_dir / "pairs").mkdir(parents=True, exist_ok=True)

    client = Entrez(
        os.environ.get("NCBI_EMAIL", ""),
        os.environ.get("NCBI_API_KEY", ""),
    )

    print("=" * 68)
    print("OBJECTIVE 4 RETRIEVAL (v6)")
    print("=" * 68)
    print(f"pairs      {len(pairs)}")
    print(f"cap        {args.cap} PMIDs per pair")
    print(
        f"rate       {'10/s (api key)' if client.api_key else '3/s (no api key)'}"
    )
    print(f"snapshot   ClinPGx {SNAPSHOT}\n", flush=True)

    gene_terms = harvest_gene_terms(
        client,
        sorted({str(g).strip() for g in pairs["gene_symbol"]}),
        args.gene_map,
        out_dir / "gene_terms.csv",
    )
    print(flush=True)

    summary = []
    for row in pairs.itertuples(index=False):
        drug = str(row.drug_name).strip()
        gene = str(row.gene_symbol).strip()
        slug = f"{drug}__{gene}".replace("/", "-")
        target = out_dir / "pairs" / f"{slug}.json"

        if target.is_file():
            payload = json.loads(target.read_text())
            summary.append(payload["summary"])
            print(f"  {slug:<34} cached", flush=True)
            continue

        queries = build_query(drug, gene, gene_terms.get(gene))
        try:
            specific_pmids, total_specific, warn_specific = search(
                client, queries["specific"], args.cap, args.page
            )
            if queries["union"] == queries["specific"]:
                pmids, total, warn_union = (
                    specific_pmids, total_specific, []
                )
            else:
                pmids, total, warn_union = search(
                    client, queries["union"], args.cap, args.page
                )
            records = fetch(client, pmids, args.batch)
        except RuntimeError as exc:
            print(f"  {slug:<34} FAILED: {exc}", flush=True)
            continue

        # specific is a subset of union, so the broad tier's own
        # contribution is exactly the difference -- no third call.
        specific_set = set(specific_pmids)
        for pmid, record in records.items():
            record["matched_tier"] = (
                "specific" if pmid in specific_set else "broad"
            )
        warned = sorted(set(warn_specific + warn_union))

        with_abstract = sum(
            1 for r in records.values() if r["abstract"]
        )
        after_snapshot = sum(
            1 for r in records.values()
            if r["year"] and r["year"] > SNAPSHOT[:4]
        )

        entry = {
            "drug_name": drug,
            "gene_symbol": gene,
            "query_specific": queries["specific"],
            "query_union": queries["union"],
            "warnings": "; ".join(warned),
            "total_matches": total,
            "total_specific": total_specific,
            "broad_only_matches": max(total - total_specific, 0),
            "retrieved": len(records),
            "coverage": (
                round(len(records) / total, 4) if total else None
            ),
            "with_abstract": with_abstract,
            "without_abstract": len(records) - with_abstract,
            "published_after_snapshot": after_snapshot,
        }
        target.write_text(json.dumps({
            "summary": entry,
            "records": list(records.values()),
        }, indent=2) + "\n")

        summary.append(entry)
        print(
            f"  {slug:<34} {len(records):>4} of {total:>5} "
            f"(symbol {total_specific:>5}, "
            f"+broad {max(total - total_specific, 0):>5}), "
            f"{with_abstract:>4} abstracts"
            f"{'  WARN' if warned else ''}",
            flush=True,
        )

    frame = pd.DataFrame(summary)
    frame.to_csv(out_dir / "retrieval_summary.csv", index=False)

    everything = []
    for path in sorted((out_dir / "pairs").glob("*.json")):
        payload = json.loads(path.read_text())
        for record in payload["records"]:
            everything.append({
                "drug_name": payload["summary"]["drug_name"],
                "gene_symbol": payload["summary"]["gene_symbol"],
                **record,
            })
    pd.DataFrame(everything).to_csv(
        out_dir / "all_records.csv", index=False
    )

    print("\n" + "=" * 68)
    print(f"pairs retrieved       {len(frame)}")
    print(f"publication records   {len(everything)}")
    if not frame.empty:
        print(
            f"total matches         "
            f"{int(frame['total_matches'].sum())}"
        )
        # Two different things, previously conflated: a pair
        # whose matches exceed the cap, and a pair where efetch
        # returned fewer records than esearch matched.
        capped = frame[frame["total_matches"] > args.cap]
        print(f"pairs over the cap    {len(capped)}")
        if len(capped):
            print("  " + ", ".join(
                f"{r.drug_name}-{r.gene_symbol} "
                f"({r.retrieved}/{r.total_matches})"
                for r in capped.itertuples(index=False)
            ))
        short = frame[
            (frame["total_matches"] <= args.cap)
            & (frame["retrieved"] < frame["total_matches"])
        ]
        if len(short):
            print(f"efetch short of esearch {len(short)}")
            print("  " + ", ".join(
                f"{r.drug_name}-{r.gene_symbol} "
                f"({r.retrieved}/{r.total_matches})"
                for r in short.itertuples(index=False)
            ))
        flagged = frame[frame["warnings"].astype(str).ne("")]
        print(f"pairs with warnings   {len(flagged)}")
        if len(flagged):
            for r in flagged.itertuples(index=False):
                print(
                    f"  {r.drug_name}-{r.gene_symbol}: "
                    f"{r.warnings}"
                )
        broad = frame[frame["broad_only_matches"] > 0]
        print(f"pairs needing broad   {len(broad)}")
    print(f"\nWrote {out_dir}")
    print(f"E-utilities calls: {client.calls}")
    return 0


if __name__ == "__main__":
    main()
