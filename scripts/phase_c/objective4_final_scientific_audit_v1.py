#!/usr/bin/env python3
"""
OBJECTIVE 4: FINAL SCIENTIFIC EVIDENCE AUDIT

Purpose
-------
Audit three selected pharmacogenomic drug-gene case studies
for curated-pair novelty, phenotype context, pathway evidence,
literature overlap and evidentiary strength.

Scientific safeguards
---------------------
1. Do not equate missing annotations with negative associations.
2. Do not equate gene-centred edges with drug-specific evidence.
3. Do not interpret absence of a PMID as proof of independence.
4. Do not present case-study selection as prospective validation.
5. Do not access model test labels for new model selection.
6. Preserve original experimental files.
7. Report unresolved questions explicitly.

Run:
python scripts/phase_c/objective4_final_scientific_audit_v1.py
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import re
import csv
import hashlib
import pandas as pd
import numpy as np

ROOT = Path("artifacts/phase_c")
OUT = ROOT / "objective4_final_scientific_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    {
        "case_id": "ketanserin_ABCB1",
        "drug": "Ketanserin",
        "gene": "ABCB1",
        "pmid": "24084745",
    },
    {
        "case_id": "quinapril_ACE",
        "drug": "Quinapril",
        "gene": "ACE",
        "pmid": "15526248",
    },
    {
        "case_id": "iloperidone_EPM2A",
        "drug": "Iloperidone",
        "gene": "EPM2A",
        "pmid": "27092952",
    },
]

# The assessment below is a literature-review annotation,
# NOT a conclusion derived from graph-edge counts.
LITERATURE_ASSESSMENT = {
    "ketanserin_ABCB1": {
        "evidence_class": "Indirect mechanistic context",
        "drug_specific_evidence": "Not established by selected PMID",
        "phenotype_domain": "Drug disposition / exposure",
        "interpretation": (
            "ABCB1 transporter biology offers mechanistic plausibility, "
            "but selected evidence does not establish a ketanserin-specific "
            "genetic response."
        ),
    },
    "quinapril_ACE": {
        "evidence_class": "Direct published pharmacogenetic investigation",
        "drug_specific_evidence": "Investigated",
        "phenotype_domain": "Vascular response",
        "interpretation": (
            "A published investigation evaluates ACE genotype in relation "
            "to quinapril response. Clinical utility or prescribing "
            "actionability is not established by this audit."
        ),
    },
    "iloperidone_EPM2A": {
        "evidence_class": "Indirect pharmacogenetic context",
        "drug_specific_evidence": "Not established by selected PMID",
        "phenotype_domain": "Schizophrenia / antipsychotic response",
        "interpretation": (
            "The selected literature provides EPM2A-related psychiatric "
            "pharmacogenetic context, but does not independently establish "
            "an iloperidone-specific effect."
        ),
    },
}

def norm(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())

def find_column(df, alternatives):
    lookup = {norm(c): c for c in df.columns}
    for name in alternatives:
        if norm(name) in lookup:
            return lookup[norm(name)]
    return None

def read_csv(path):
    if not path.exists():
        print("MISSING:", path)
        return None
    result = pd.read_csv(path, low_memory=False)
    print("LOADED:", path, "rows=", len(result))
    return result

def export(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    print("SAVED:", path)
    return path

def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def summarise_record(value, max_chars=3500):
    if value is None:
        return "NOT_AVAILABLE"
    text = json.dumps(
        value, ensure_ascii=False, default=str
    )
    return text[:max_chars]

def candidate_source_files():
    """Look for likely pair-level evidence or curated-pair tables.

    Filenames alone do not establish that a file is an
    authoritative curated universe.
    """
    patterns = [
        "*curated*pair*.csv",
        "*drug*gene*.csv",
        "*association*.csv",
        "*case*explanation*.csv",
        "*known*pair*.csv",
        "*positive*pair*.csv",
        "*novel*pair*.csv",
    ]
    found = set()
    for pattern in patterns:
        found.update(ROOT.rglob(pattern))
    return sorted(
        p for p in found
        if "objective4_final_scientific_audit_v1" not in str(p)
        and p.stat().st_size < 150_000_000
    )

def match_pairs(df, case):
    drug_col = find_column(df, [
        "drug", "drug_name", "chemical",
        "chemical_name", "drug_label"
    ])
    gene_col = find_column(df, [
        "gene", "gene_symbol", "gene_name",
        "target_gene"
    ])
    if not drug_col or not gene_col:
        return None

    drug_series = df[drug_col].astype(str).map(norm)
    gene_series = df[gene_col].astype(str).map(norm)

    mask = (
        drug_series.eq(norm(case["drug"]))
        & gene_series.eq(norm(case["gene"]))
    )

    return df.loc[mask].copy()

# ============================================================
# 1. SOURCE INVENTORY
# ============================================================

print("\n=== 1. SOURCE INVENTORY ===")

required_sources = {
    "phenotype_json":
        ROOT / "phenotype_evidence_v1.json",
    "publication_overlap":
        ROOT / "objective4_publication_overlap_v1.csv",
    "gene_evidence":
        ROOT / "dissertation_outputs_final_v1/tables/"
        "O4_Table3_Gene_Centred_Graph_Evidence.csv",
    "case_explanations":
        ROOT / "cross_model_case_explanations_v1.csv",
    "graph_explanations":
        ROOT / "cross_model_graph_explanations_v1.csv",
    "graph_perturbations":
        ROOT / "cross_model_case_explanations_graph_run_v1.csv",
}

inventory = []
for label, path in required_sources.items():
    inventory.append({
        "Source": label,
        "Path": str(path),
        "Exists": path.is_file(),
        "SHA256": hash_file(path) if path.is_file() else "",
    })

export(
    pd.DataFrame(inventory),
    "O4_Table1_Input_Source_Inventory.csv"
)

# ============================================================
# 2. ORIGINAL PHENOTYPE EVIDENCE
# ============================================================

print("\n=== 2. PHENOTYPE EVIDENCE ===")

phenotype_path = required_sources["phenotype_json"]

if phenotype_path.exists():
    with open(phenotype_path, encoding="utf-8") as f:
        phenotype = json.load(f)
else:
    phenotype = {}

stored_cases = phenotype.get("cases", {})
if not isinstance(stored_cases, dict):
    stored_cases = {}

phenotype_rows = []

for case in CASES:
    record = stored_cases.get(case["case_id"])

    phenotype_rows.append({
        "Case": case["case_id"],
        "Drug": case["drug"],
        "Gene": case["gene"],
        "Record present": record is not None,
        "Original phenotype evidence JSON":
            summarise_record(record),
        "Verification note": (
            "Original saved evidence available"
            if record is not None
            else "MISSING: cannot confirm phenotype record"
        ),
    })

export(
    pd.DataFrame(phenotype_rows),
    "O4_Table2_Original_Phenotype_Evidence.csv"
)

# ============================================================
# 3. GENE-CENTRED NETWORK CONTEXT
# ============================================================

print("\n=== 3. GENE-CENTRED EVIDENCE ===")

gene_df = read_csv(required_sources["gene_evidence"])

gene_rows = []

for case in CASES:
    result = {
        "Case": case["case_id"],
        "Gene": case["gene"],
        "Incident graph edges": np.nan,
        "ClinPGx edges": np.nan,
        "Reactome edges": np.nan,
        "STRING edges": np.nan,
        "Evidence scope": "Gene-centred network context",
    }

    if gene_df is not None:
        gene_col = find_column(gene_df, ["Gene"])
        if gene_col:
            subset = gene_df[
                gene_df[gene_col].astype(str).map(norm)
                == norm(case["gene"])
            ]

            if len(subset) == 1:
                row = subset.iloc[0]

                incident_col = find_column(
                    gene_df, ["Incident edges"]
                )
                if incident_col:
                    result["Incident graph edges"] = row[incident_col]

                clin_cols = [
                    c for c in gene_df.columns
                    if c.startswith("ClinPGx|")
                ]
                reactome_cols = [
                    c for c in gene_df.columns
                    if c.startswith("Reactome|")
                ]
                string_cols = [
                    c for c in gene_df.columns
                    if c.startswith("STRING|")
                ]

                def total(cols):
                    if not cols:
                        return np.nan
                    return pd.to_numeric(
                        row[cols], errors="coerce"
                    ).sum()

                result["ClinPGx edges"] = total(clin_cols)
                result["Reactome edges"] = total(reactome_cols)
                result["STRING edges"] = total(string_cols)

    gene_rows.append(result)

export(
    pd.DataFrame(gene_rows),
    "O4_Table3_Gene_Centred_Context.csv"
)

# ============================================================
# 4. SELECTED PUBLICATION OVERLAP
# ============================================================

print("\n=== 4. PUBLICATION OVERLAP ===")

overlap_df = read_csv(required_sources["publication_overlap"])
overlap_rows = []

for case in CASES:
    result = {
        "Case": case["case_id"],
        "Drug": case["drug"],
        "Gene": case["gene"],
        "Selected PMID": case["pmid"],
        "Incident ClinPGx edges": np.nan,
        "Edges containing PMID": np.nan,
        "PMID overlap detected": "NOT_VERIFIED",
        "Independence conclusion":
            "NOT_ESTABLISHED",
    }

    if overlap_df is not None:
        drug_col = find_column(overlap_df, ["drug"])
        gene_col = find_column(overlap_df, ["gene"])

        if drug_col and gene_col:
            matched = match_pairs(overlap_df, case)

            if matched is not None and len(matched) == 1:
                r = matched.iloc[0]

                pmid_col = find_column(
                    overlap_df, ["literature_pmid"]
                )
                if pmid_col:
                    assert str(int(r[pmid_col])) == case["pmid"]

                result["Incident ClinPGx edges"] = r[
                    "incident_clinpgx_edges"
                ]
                result["Edges containing PMID"] = r[
                    "edges_containing_pmid"
                ]

                count = int(r["edges_containing_pmid"])
                result["PMID overlap detected"] = bool(count > 0)

                if count > 0:
                    result["Independence conclusion"] = (
                        "SELECTED PUBLICATION ALREADY IN GRAPH"
                    )
                else:
                    result["Independence conclusion"] = (
                        "NO SELECTED-PMID OVERLAP DETECTED; "
                        "INDEPENDENCE NOT PROVEN"
                    )

    overlap_rows.append(result)

export(
    pd.DataFrame(overlap_rows),
    "O4_Table4_Publication_Overlap_Audit.csv"
)

# ============================================================
# 5. CASE-STUDY RANKS AND MODEL PERTURBATIONS
# ============================================================

print("\n=== 5. CASE STUDY MODEL EVIDENCE ===")

model_sources = {
    "case_predictions":
        required_sources["case_explanations"],
    "graph_explanations":
        required_sources["graph_explanations"],
    "graph_perturbations":
        required_sources["graph_perturbations"],
}

matched_model_rows = []

for source_name, path in model_sources.items():
    df = read_csv(path)
    if df is None:
        continue

    for case in CASES:
        matched = match_pairs(df, case)

        # Some tables identify cases through one combined column.
        if matched is None:
            case_col = find_column(
                df, ["case", "case_id", "pair"]
            )
            if case_col:
                combined = df[case_col].astype(str).map(norm)
                matched = df[
                    combined.str.contains(
                        norm(case["drug"]), regex=False
                    )
                    & combined.str.contains(
                        norm(case["gene"]), regex=False
                    )
                ]

        if matched is None or matched.empty:
            continue

        for _, r in matched.iterrows():
            row = {
                "Source": source_name,
                "Case": case["case_id"],
            }

            for col in df.columns:
                value = r[col]
                row[col] = (
                    value.item()
                    if isinstance(value, np.generic)
                    else value
                )

            matched_model_rows.append(row)

if matched_model_rows:
    export(
        pd.DataFrame(matched_model_rows),
        "O4_Table5_Saved_Case_Prediction_Records.csv"
    )
else:
    export(
        pd.DataFrame([{
            "Status":
                "NO MATCHING PAIR-LEVEL RECORDS FOUND"
        }]),
        "O4_Table5_Saved_Case_Prediction_Records.csv"
    )

# ============================================================
# 6. CURATED-PAIR NOVELTY SCREENING
# ============================================================

print("\n=== 6. CURATED PAIR SCREENING ===")

potential_sources = candidate_source_files()

candidate_log = []
screening_results = []

for path in potential_sources:
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        candidate_log.append({
            "Path": str(path),
            "Readable": False,
            "Reason": str(exc)[:300],
        })
        continue

    has_drug = find_column(df, [
        "drug", "drug_name", "chemical", "chemical_name"
    ])
    has_gene = find_column(df, [
        "gene", "gene_symbol", "gene_name", "target_gene"
    ])

    candidate_log.append({
        "Path": str(path),
        "Readable": True,
        "Rows": len(df),
        "Has drug column": bool(has_drug),
        "Has gene column": bool(has_gene),
        "Reason": "",
    })

    if not has_drug or not has_gene:
        continue

    for case in CASES:
        matching = match_pairs(df, case)

        if matching is not None and len(matching):
            screening_results.append({
                "Case": case["case_id"],
                "Source": str(path),
                "Matching rows": len(matching),
                "Status": "PAIR FOUND IN CANDIDATE FILE",
                "Important caveat": (
                    "Filename or columns do not prove that "
                    "this table is the authoritative curated "
                    "association universe."
                ),
            })

export(
    pd.DataFrame(candidate_log),
    "O4_Table6_Candidate_Source_Screening.csv"
)

if screening_results:
    export(
        pd.DataFrame(screening_results),
        "O4_Table7_Potential_Pair_Matches.csv"
    )
else:
    export(
        pd.DataFrame([{
            "Case": case["case_id"],
            "Status": "NO MATCH IN SCREENED CSV FILES",
            "Important caveat": (
                "Absence from searched files does NOT establish "
                "that the association is novel."
            ),
        } for case in CASES]),
        "O4_Table7_Potential_Pair_Matches.csv"
    )

# Correctly retain novelty as unresolved without an
# authoritative curated-pair database and identifier mapping.
novelty_rows = []

for case in CASES:
    matches = [
        item for item in screening_results
        if item["Case"] == case["case_id"]
    ]

    novelty_rows.append({
        "Case": case["case_id"],
        "Drug": case["drug"],
        "Gene": case["gene"],
        "Candidate-file matches": len(matches),
        "Verified curated-pair status": "NOT_ESTABLISHED",
        "Verified novel status": "NOT_ESTABLISHED",
        "Required next check": (
            "Query authoritative pre-split curated "
            "drug-gene association universe using "
            "canonical drug and gene IDs."
        ),
    })

export(
    pd.DataFrame(novelty_rows),
    "O4_Table8_Novelty_Assessment.csv"
)

# ============================================================
# 7. FINAL EVIDENCE MATRIX
# ============================================================

print("\n=== 7. EVIDENCE MATRIX ===")

phenotype_by_case = {
    r["Case"]: r for r in phenotype_rows
}
gene_by_case = {
    r["Case"]: r for r in gene_rows
}
overlap_by_case = {
    r["Case"]: r for r in overlap_rows
}
novelty_by_case = {
    r["Case"]: r for r in novelty_rows
}

matrix_rows = []

for case in CASES:
    cid = case["case_id"]
    assessment = LITERATURE_ASSESSMENT[cid]
    p = phenotype_by_case[cid]
    g = gene_by_case[cid]
    o = overlap_by_case[cid]
    n = novelty_by_case[cid]

    matrix_rows.append({
        "Case": cid,
        "Drug": case["drug"],
        "Gene": case["gene"],
        "Phenotype domain": assessment["phenotype_domain"],
        "Original phenotype record available":
            p["Record present"],
        "Incident gene edges": g["Incident graph edges"],
        "ClinPGx incident edges": g["ClinPGx edges"],
        "Reactome incident edges": g["Reactome edges"],
        "STRING incident edges": g["STRING edges"],
        "Drug-specific published evidence":
            assessment["drug_specific_evidence"],
        "Literature evidence class":
            assessment["evidence_class"],
        "Selected PMID": case["pmid"],
        "Selected PMID overlap": o["PMID overlap detected"],
        "Publication independence":
            o["Independence conclusion"],
        "Verified curated-pair status":
            n["Verified curated-pair status"],
        "Verified novel status":
            n["Verified novel status"],
        "Pathway-to-drug-specific link verified":
            "NOT_ESTABLISHED",
        "Biological interpretation":
            assessment["interpretation"],
        "Validation status": (
            "EXPLORATORY CONTEXTUALISATION; "
            "NOT EXPERIMENTAL VALIDATION"
        ),
    })

matrix = pd.DataFrame(matrix_rows)

export(
    matrix,
    "O4_Table9_Final_Drug_Gene_Phenotype_Evidence_Matrix.csv"
)

# ============================================================
# 8. QA AND FINAL SCIENTIFIC ASSESSMENT
# ============================================================

print("\n=== 8. QA ===")

assert len(matrix) == 3
assert matrix["Case"].is_unique
assert set(matrix["Case"]) == {
    c["case_id"] for c in CASES
}

verified_overlap = [
    r for r in overlap_rows
    if isinstance(r["PMID overlap detected"], bool)
]

if len(verified_overlap) == 3:
    flags = {
        r["Case"]: r["PMID overlap detected"]
        for r in verified_overlap
    }

    assert flags["ketanserin_ABCB1"] is False
    assert flags["quinapril_ACE"] is False
    assert flags["iloperidone_EPM2A"] is True

report = f"""# OBJECTIVE 4: FINAL SCIENTIFIC AUDIT

Generated (UTC): {datetime.now(timezone.utc).isoformat()}

## Recommended objective

To biologically contextualise selected predicted
drug-gene associations using phenotype, pathway and
published pharmacogenomic evidence, and critically
assess the specificity, strength and independence
of the supporting evidence.

## Evidence reviewed

- Ketanserin-ABCB1
- Quinapril-ACE
- Iloperidone-EPM2A

## Scientific conclusions

1. This is an exploratory biological contextualisation
   of three selected cases, not prospective validation.

2. Gene-centred ClinPGx, Reactome and STRING edge counts
   describe graph structure, not direct drug-specific
   pharmacogenomic evidence.

3. Selected-PMID publication overlap is limited to
   publications attached to audited incident ClinPGx
   edges. It is not a comprehensive independence test.

4. The curated-pair novelty status remains unresolved
   unless an authoritative complete pre-split association
   universe and canonical identifier mapping are audited.

5. Phenotype and pathway descriptions must be supported
   by the original evidence records and cited publications.

6. Selected-case analyses cannot establish the general
   biological validity of the full ranked candidate set.

## Outputs

O4_Table1_Input_Source_Inventory.csv
O4_Table2_Original_Phenotype_Evidence.csv
O4_Table3_Gene_Centred_Context.csv
O4_Table4_Publication_Overlap_Audit.csv
O4_Table5_Saved_Case_Prediction_Records.csv
O4_Table6_Candidate_Source_Screening.csv
O4_Table7_Potential_Pair_Matches.csv
O4_Table8_Novelty_Assessment.csv
O4_Table9_Final_Drug_Gene_Phenotype_Evidence_Matrix.csv

## Required manual verification before presentation

- Confirm canonical chemical/gene IDs for all pairs.
- Confirm cases are absent from the complete pre-split
  curated association universe before claiming novelty.
- Verify whether phenotype associations are drug-specific.
- Verify all literature evidence against original articles.
- Record exactly how the three examples were selected.
- Check whether evidence was present before model training.

## Recommended presentation conclusion

The selected predictions demonstrate varying degrees
of published pharmacogenetic plausibility and available
gene-centred biological context. The study does not
establish clinical utility, prospective biological
validation, or fully independent confirmation.
"""

(OUT / "O4_Final_Scientific_Audit_Report.md").write_text(report)

manifest = {
    "Objective": 4,
    "Case count": len(CASES),
    "Cases": [c["case_id"] for c in CASES],
    "Phenotype source present": phenotype_path.exists(),
    "Publication overlap source present":
        required_sources["publication_overlap"].exists(),
    "Gene evidence source present":
        required_sources["gene_evidence"].exists(),
    "Curated pair novelty confirmed": False,
    "Prospective validation performed": False,
    "Original experimental outputs modified": False,
    "Important limitation": (
        "Literature classifications are review annotations. "
        "The script does not independently retrieve or verify "
        "published papers."
    )
}

(OUT / "audit_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\n" + "="*70)
print("OBJECTIVE 4 SCIENTIFIC AUDIT COMPLETED")
print("="*70)

print("\nFINAL EVIDENCE MATRIX")
print(matrix[
    [
        "Drug",
        "Gene",
        "Literature evidence class",
        "Selected PMID overlap",
        "Verified novel status",
    ]
].to_string(index=False))

print("\nOUTPUT DIRECTORY:", OUT)
print("\nFINAL STATUS:")
print("Evidence records consolidated.")
print("Selected publication overlap checked.")
print("Curated-pair novelty requires authoritative source.")
print("No unsupported biological validation claims made.")
