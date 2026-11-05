from pathlib import Path
import json
import re
import pandas as pd

SOURCE = Path(
    "artifacts/split_graphs/v5_cold_drug_targetmasked_v1/"
    "seed_17/training_message_passing_edges.csv"
)

OUT = Path(
    "artifacts/phase_c/clinpgx_gene_evidence_seed17_v1.json"
)

edges = pd.read_csv(
    SOURCE, dtype=str, keep_default_na=False
)

clin = edges.loc[
    edges["source_database"].eq("ClinPGx")
].copy()

clin["type_a"] = clin["node_a"].str.split(":", n=1).str[0]
clin["type_b"] = clin["node_b"].str.split(":", n=1).str[0]
clin["family"] = clin["type_a"] + "__" + clin["type_b"]

families = [
    "Disease__Gene",
    "Gene__Gene",
    "Gene__Variant",
    "Gene__Haplotype",
    "Disease__Variant",
    "Disease__Haplotype"
]

def pmids(value):
    return set(re.findall(r"\b\d{6,9}\b", str(value)))

records = {}

print("=== CLINPGX GENE-CENTRED EVIDENCE AUDIT ===")

for family in families:
    subset = clin.loc[clin["family"].eq(family)].copy()
    assert len(subset) > 0, family

    all_pmids = set()
    missing_pmids = 0

    for value in subset["PMIDs"]:
        found = pmids(value)
        all_pmids.update(found)
        if not found:
            missing_pmids += 1

    associations = (
        subset["Association"]
        .str.strip()
        .str.lower()
        .value_counts()
        .to_dict()
    )

    evidence_counts = (
        subset["Evidence"]
        .str.strip()
        .value_counts()
        .head(10)
        .to_dict()
    )

    records[family] = {
        "edges": len(subset),
        "missing_parseable_pmids": missing_pmids,
        "distinct_parseable_pmids": len(all_pmids),
        "association_states": associations,
        "evidence_categories_top10": evidence_counts,
        "source_ids_complete": bool(
            subset["source_edge_id"].str.strip().ne("").all()
            and subset["first_source_row"].str.strip().ne("").all()
        )
    }

    print(f"\n{family}")
    print("Edges:", len(subset))
    print("Distinct parseable PMIDs:", len(all_pmids))
    print("Edges without parseable PMIDs:", missing_pmids)
    print("Association states:", associations)
    print("Evidence categories:", evidence_counts)
    print(
        "Source IDs complete:",
        records[family]["source_ids_complete"]
    )

OUT.write_text(json.dumps({
    "audit": "clinpgx_gene_evidence_v1",
    "seed": 17,
    "scope": "Retained nonchemical ClinPGx edges only",
    "test_supervision_accessed": False,
    "pmid_parsing_note": (
        "Matches 6-9 digit numeric tokens; not a complete "
        "validation of every source PMID format."
    ),
    "families": records
}, indent=2) + "\n")

print("\nSaved:", OUT)
print("No validation or test supervision accessed.")
print("SUCCESS: Gene-centred evidence characterised.")
