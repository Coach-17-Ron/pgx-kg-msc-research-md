from pathlib import Path
from collections import defaultdict
import json
import pandas as pd
from rdkit import Chem

ROOT = Path("data/raw/ssi_ddi/source/data")
OUT = Path("reports/ssi_ddi_overlap")

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite {OUT}"
    )

ssi = pd.read_csv(
    ROOT / "drug_smiles.csv",
    dtype=str,
    keep_default_na=False
)

clin = pd.read_csv(
    "data/raw/clinpgx/chemicals.tsv",
    sep="\t",
    dtype=str,
    keep_default_na=False
)

graph = pd.read_csv(
    "artifacts/graphs/clinpgx_string_reactome_v1/nodes.csv",
    dtype=str,
    keep_default_na=False
)

required_ssi = {"drug_id", "smiles"}
required_clin = {
    "PharmGKB Accession Id", "Name", "SMILES", "Type"
}

assert required_ssi.issubset(ssi.columns)
assert required_clin.issubset(clin.columns)

assert ssi["drug_id"].is_unique
assert clin["PharmGKB Accession Id"].is_unique

chemical_ids = set(
    graph.loc[
        graph["node_type"] == "Chemical",
        "source_id"
    ]
)

clin = clin[
    clin["PharmGKB Accession Id"].isin(chemical_ids)
].copy()

def canonical(smiles):
    if not str(smiles).strip():
        return ""

    mol = Chem.MolFromSmiles(str(smiles).strip())

    if mol is None:
        return ""

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )

ssi["canonical_smiles"] = ssi["smiles"].map(canonical)
clin["canonical_smiles"] = clin["SMILES"].map(canonical)

# Exact structure matching only, not identity confirmation.
ssi_valid = ssi[ssi["canonical_smiles"].ne("")]
clin_valid = clin[clin["canonical_smiles"].ne("")]

matches = ssi_valid.merge(
    clin_valid,
    on="canonical_smiles",
    how="inner",
    suffixes=("_ssi", "_clin")
)

# Reject ambiguous structures for automatic eligibility.
ssi_counts = matches.groupby("drug_id")[
    "PharmGKB Accession Id"
].nunique()

clin_counts = matches.groupby(
    "PharmGKB Accession Id"
)["drug_id"].nunique()

unique_ssi = set(ssi_counts[ssi_counts == 1].index)
unique_clin = set(clin_counts[clin_counts == 1].index)

one_to_one = matches[
    matches["drug_id"].isin(unique_ssi)
    & matches["PharmGKB Accession Id"].isin(unique_clin)
].drop_duplicates(
    ["drug_id", "PharmGKB Accession Id"]
)

OUT.mkdir(parents=True)

matches.to_csv(
    OUT / "all_exact_structure_matches.csv",
    index=False
)

one_to_one.to_csv(
    OUT / "candidate_one_to_one_matches.csv",
    index=False
)

summary = {
    "ssi_drugs": len(ssi),
    "ssi_valid_smiles": len(ssi_valid),
    "clinpgx_graph_chemicals": len(clin),
    "clinpgx_valid_smiles": len(clin_valid),
    "exact_structure_match_rows": len(matches),
    "candidate_one_to_one_drug_matches": len(one_to_one),
    "note": (
        "Exact isomeric canonical SMILES candidates only. "
        "No drug identities have been confirmed or merged."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== SSI-DDI / CLINPGX OVERLAP ===")
print(json.dumps(summary, indent=2))
print("\nSaved to:", OUT)
