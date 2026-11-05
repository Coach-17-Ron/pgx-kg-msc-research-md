from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

SRC = Path("reports/recovered_molecular_cohort_v1/updated_cohort.csv")
OUT = Path("data/processed/v5_molecular_features_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

df = pd.read_csv(SRC, dtype=str, keep_default_na=False)
df = df[df["primary_screening_candidate"].str.lower() == "true"].copy()
df = df.sort_values("node_key").reset_index(drop=True)

assert len(df) == 947
assert df["node_key"].is_unique

generator = GetMorganGenerator(radius=2, fpSize=2048)

fingerprints = []
descriptors = []
metadata = []

for row in df.to_dict("records"):
    mol = Chem.MolFromSmiles(row["canonical_smiles"])
    if mol is None:
        raise ValueError(f"Invalid SMILES: {row['node_key']}")

    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"Multifragment: {row['node_key']}")

    fp = np.asarray(generator.GetFingerprint(mol), dtype=np.uint8)
    assert fp.shape == (2048,)

    fingerprints.append(fp)
    descriptors.append([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        Descriptors.FractionCSP3(mol),
        mol.GetNumHeavyAtoms(),
    ])

    metadata.append({
        "node_key": row["node_key"],
        "clinpgx_id": row["source_id"],
        "name": row["Name"],
        "chemical_type": row["Type"],
        "canonical_smiles": row["canonical_smiles"],
        "smiles_provenance": row.get("smiles_provenance", "ClinPGx"),
        "newly_recovered": row["newly_recovered"],
        "positive_targets": row["associated"],
        "structure_group": hashlib.sha256(
            row["canonical_smiles"].encode()
        ).hexdigest()[:20],
    })

X_fp = np.stack(fingerprints)
X_desc = np.asarray(descriptors, dtype=np.float32)

assert X_fp.shape == (947, 2048)
assert X_desc.shape == (947, 9)
assert np.isfinite(X_desc).all()

OUT.mkdir(parents=True)

np.savez_compressed(
    OUT / "features.npz",
    fingerprints=X_fp,
    descriptors_raw=X_desc,
)

metadata_df = pd.DataFrame(metadata)
metadata_df.to_csv(OUT / "drug_feature_index.csv", index=False)

descriptor_names = [
    "MolWt", "MolLogP", "TPSA", "HBD", "HBA",
    "RotatableBonds", "RingCount", "FractionCSP3",
    "HeavyAtomCount"
]

summary = {
    "drugs": len(metadata_df),
    "fingerprint_bits": 2048,
    "morgan_radius": 2,
    "descriptor_names": descriptor_names,
    "rdkit_version": rdBase.rdkitVersion,
    "newly_recovered_drugs": int(
        metadata_df["newly_recovered"].str.lower().eq("true").sum()
    ),
    "unique_structure_groups": int(
        metadata_df["structure_group"].nunique()
    ),
    "descriptor_normalisation": (
        "Not performed. Fit normalisation using training drugs only."
    ),
    "warning": (
        "Provisional screening features. Do not train until "
        "recovered structure validation and leakage-safe splits."
    )
}

(OUT / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")

print("\n=== V5 MOLECULAR FEATURES ===")
print(json.dumps(summary, indent=2))
print("Fingerprint matrix:", X_fp.shape)
print("Descriptor matrix:", X_desc.shape)
print("\nSUCCESS: Molecular features generated.")
