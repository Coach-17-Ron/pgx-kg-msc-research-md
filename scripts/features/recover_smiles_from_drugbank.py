from pathlib import Path
import pandas as pd
import json
import re
from rdkit import Chem

INV = Path(
    "data/processed/v5_molecular_eligibility_v1/"
    "chemical_inventory.csv"
)

SSI = Path(
    "data/raw/ssi_ddi/source/data/drug_smiles.csv"
)

LABELS = Path(
    "data/processed/clinpgx_v1/drug_gene_labels.csv"
)

OUT = Path(
    "data/processed/v5_smiles_recovery_drugbank_v1"
)

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite {OUT}"
    )

inventory = pd.read_csv(
    INV, dtype=str, keep_default_na=False
)

ssi = pd.read_csv(
    SSI, dtype=str, keep_default_na=False
)

labels = pd.read_csv(
    LABELS, dtype=str, keep_default_na=False
)

assert inventory["source_id"].is_unique
assert ssi["drug_id"].is_unique
assert {"drug_id", "gene_id", "association"}.issubset(labels)

def drugbank_ids(value):
    return sorted(set(
        re.findall(
            r"\bDB\d{5}\b",
            str(value),
            flags=re.I
        )
    ))

def canonical(value):
    value = str(value).strip()

    if not value:
        return "", 0

    mol = Chem.MolFromSmiles(value)

    if mol is None:
        return "", 0

    return (
        Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True
        ),
        len(Chem.GetMolFrags(mol))
    )

ssi_map = {}

for row in ssi.itertuples(index=False):
    smiles, fragments = canonical(row.smiles)

    ssi_map[str(row.drug_id).upper()] = {
        "original_smiles": row.smiles,
        "canonical_smiles": smiles,
        "fragments": fragments
    }

missing = inventory[
    inventory["smiles_status"] == "missing"
].copy()

positive_drugs = set(
    labels.loc[
        labels["association"] == "associated",
        "drug_id"
    ]
)

records = []

for row in missing.to_dict("records"):
    ids = drugbank_ids(
        row.get("Cross-references", "")
    )

    matched_ids = [
        dbid for dbid in ids
        if dbid in ssi_map
    ]

    status = ""
    recovered = ""
    selected_id = ""
    fragments = 0

    if not ids:
        status = "no_drugbank_identifier"

    elif not matched_ids:
        status = "not_in_ssi_ddi"

    elif len(matched_ids) > 1:
        status = "multiple_drugbank_matches_review"

    else:
        selected_id = matched_ids[0]
        candidate = ssi_map[selected_id]

        recovered = candidate["canonical_smiles"]
        fragments = candidate["fragments"]

        if not recovered:
            status = "invalid_source_smiles"

        elif fragments > 1:
            status = "multifragment_review"

        elif "Drug Class" in str(
            row.get("Type", "")
        ).split(", "):
            status = "drug_class_review"

        else:
            status = "provisional_recovery"

    records.append({
        "node_key": row["node_key"],
        "clinpgx_id": row["source_id"],
        "name": row.get("Name", ""),
        "chemical_type": row.get("Type", ""),
        "has_positive_targets": (
            row["source_id"] in positive_drugs
        ),
        "drugbank_ids": "|".join(ids),
        "matching_drugbank_ids": "|".join(matched_ids),
        "selected_drugbank_id": selected_id,
        "recovered_smiles": recovered,
        "fragment_count": fragments,
        "recovery_status": status,
        "source_database": "SSI-DDI_DrugBank_derived"
    })

results = pd.DataFrame(records)

# Ensure a DrugBank ID has not been provisionally
# assigned to multiple ClinPGx entities.
accepted = results[
    results["recovery_status"] == "provisional_recovery"
]

duplicate_ids = set(
    accepted.loc[
        accepted.duplicated(
            "selected_drugbank_id",
            keep=False
        ),
        "selected_drugbank_id"
    ]
)

results.loc[
    results["selected_drugbank_id"].isin(duplicate_ids),
    "recovery_status"
] = "duplicate_drugbank_identity_review"

# Keep source inventory intact; create a new copy.
updated = inventory.copy()

recovery_map = dict(zip(
    results.loc[
        results["recovery_status"] == "provisional_recovery",
        "source_id" if "source_id" in results.columns
        else "clinpgx_id"
    ],
    results.loc[
        results["recovery_status"] == "provisional_recovery",
        "recovered_smiles"
    ]
))

mask = (
    updated["smiles_status"].eq("missing")
    & updated["source_id"].isin(recovery_map)
)

updated["smiles_provenance"] = "ClinPGx"

updated.loc[mask, "canonical_smiles"] = (
    updated.loc[mask, "source_id"].map(recovery_map)
)

updated.loc[mask, "smiles_status"] = "valid"
updated.loc[mask, "smiles_provenance"] = (
    "SSI-DDI_DrugBank_derived"
)

updated.loc[mask, "num_fragments"] = "1"
updated.loc[mask, "has_multiple_fragments"] = "False"

# Raw ClinPGx SMILES remains untouched. The recovered
# representation is stored in canonical_smiles only.
OUT.mkdir(parents=True)

results.to_csv(
    OUT / "smiles_recovery_audit.csv",
    index=False
)

updated.to_csv(
    OUT / "chemical_inventory_with_recovery.csv",
    index=False
)

summary = {
    "missing_before": len(missing),
    "recovery_status": {
        str(k): int(v)
        for k, v in results[
            "recovery_status"
        ].value_counts().items()
    },
    "provisional_recoveries": int(
        results["recovery_status"]
        .eq("provisional_recovery").sum()
    ),
    "recovered_positive_label_drugs": int(
        (
            results["recovery_status"]
            .eq("provisional_recovery")
            & results["has_positive_targets"]
        ).sum()
    ),
    "valid_smiles_before": int(
        inventory["smiles_status"].eq("valid").sum()
    ),
    "valid_smiles_after": int(
        updated["smiles_status"].eq("valid").sum()
    ),
    "note": (
        "Provisional identifier-based recovery. "
        "Cross-database identity and chemical form "
        "require final validation before model use."
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== DRUGBANK SMILES RECOVERY ===")
print(json.dumps(summary, indent=2))
print("\nOutput:", OUT)
print("Original ClinPGx and V5 graph unchanged.")
