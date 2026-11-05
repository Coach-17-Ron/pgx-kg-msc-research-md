from pathlib import Path
from collections import Counter
import json
import hashlib
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

ROOT = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
RAW = Path("data/raw/clinpgx/chemicals.tsv")
OUT = Path("data/processed/v5_molecular_eligibility_v1")

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing artifact: {OUT}"
    )

nodes = pd.read_csv(
    ROOT / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

chemicals = pd.read_csv(
    RAW,
    sep="\t",
    dtype=str,
    keep_default_na=False
)

required = {
    "PharmGKB Accession Id",
    "Name",
    "Type",
    "SMILES"
}
assert required.issubset(chemicals.columns)

graph_chemicals = nodes.loc[
    nodes["node_type"].eq("Chemical"),
    ["node_key", "source_id"]
].copy()

assert len(graph_chemicals) == 1341
assert graph_chemicals["node_key"].is_unique
assert chemicals["PharmGKB Accession Id"].is_unique

inventory = graph_chemicals.merge(
    chemicals,
    left_on="source_id",
    right_on="PharmGKB Accession Id",
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(inventory) == 1341

def classify_smiles(value):
    value = str(value).strip()

    if not value:
        return {
            "smiles_status": "missing",
            "canonical_smiles": "",
            "num_atoms": "",
            "num_fragments": "",
            "molecular_weight": "",
        }

    mol = Chem.MolFromSmiles(value)

    if mol is None:
        return {
            "smiles_status": "invalid",
            "canonical_smiles": "",
            "num_atoms": "",
            "num_fragments": "",
            "molecular_weight": "",
        }

    fragments = Chem.GetMolFrags(mol)

    return {
        "smiles_status": "valid",
        "canonical_smiles": Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True
        ),
        "num_atoms": mol.GetNumAtoms(),
        "num_fragments": len(fragments),
        "molecular_weight": round(
            Descriptors.MolWt(mol), 4
        )
    }

features = pd.DataFrame(
    inventory["SMILES"].map(classify_smiles).tolist(),
    index=inventory.index
)

inventory = pd.concat(
    [inventory, features],
    axis=1
)

# A classification audit, not automatic exclusion.
inventory["type_normalised"] = (
    inventory["Type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

inventory["has_multiple_fragments"] = (
    pd.to_numeric(
        inventory["num_fragments"],
        errors="coerce"
    ).gt(1)
)

# Chemical structures may overlap across several
# ClinPGx entities. Report, don't merge.
valid = inventory[
    inventory["smiles_status"].eq("valid")
].copy()

duplicate_structures = valid[
    valid.duplicated(
        "canonical_smiles",
        keep=False
    )
].sort_values("canonical_smiles")

OUT.mkdir(parents=True)

inventory.to_csv(
    OUT / "chemical_inventory.csv",
    index=False
)

duplicate_structures.to_csv(
    OUT / "duplicate_structure_candidates.csv",
    index=False
)

def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)
    return h.hexdigest()

summary = {
    "graph_version": "clinpgx_string_reactome_ddi_v1",
    "rdkit_version": rdBase.rdkitVersion,
    "total_graph_chemicals": len(inventory),
    "catalogue_matched": int(
        inventory["_merge"].eq("both").sum()
    ),
    "smiles_status": {
        str(k): int(v)
        for k, v in inventory[
            "smiles_status"
        ].value_counts().items()
    },
    "chemical_types": {
        str(k): int(v)
        for k, v in inventory[
            "Type"
        ].value_counts().items()
    },
    "valid_multifragment_structures": int(
        (
            inventory["smiles_status"].eq("valid")
            & inventory["has_multiple_fragments"]
        ).sum()
    ),
    "duplicate_structure_rows": len(
        duplicate_structures
    ),
    "v5_nodes_sha256": filehash(
        ROOT / "nodes.csv"
    ),
    "eligibility_policy": (
        "Descriptive audit only. No compounds "
        "automatically included or excluded."
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== V5 MOLECULAR ELIGIBILITY AUDIT ===")
print("RDKit:", rdBase.rdkitVersion)
print("Graph chemicals:", len(inventory))
print("Catalogue matched:", summary["catalogue_matched"])

print("\nSMILES status:")
print(inventory["smiles_status"].value_counts())

print("\nChemical types:")
print(inventory["Type"].value_counts().to_string())

print("\nValid multi-fragment structures:",
      summary["valid_multifragment_structures"])

print("\nDuplicate-structure rows:",
      summary["duplicate_structure_rows"])

print("\nSUCCESS: Molecular inventory created.")
print("Output:", OUT)
