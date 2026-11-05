from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import time
import urllib.error
import urllib.request

import pandas as pd
from rdkit import Chem, rdBase

BASE = Path("data/processed/v5_smiles_recovery_drugbank_v1")
SOURCE = BASE / "chemical_inventory_with_recovery.csv"
OUT = Path("data/processed/v5_smiles_recovery_pubchem_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

inventory = pd.read_csv(
    SOURCE, dtype=str, keep_default_na=False
)

assert inventory["source_id"].is_unique

missing = inventory[
    inventory["smiles_status"].eq("missing")
].copy()

assert len(missing) == 451

CID_COL = "PubChem Compound Identifiers"
assert CID_COL in missing.columns

def extract_cids(value):
    value = str(value).strip()
    if not value:
        return []

    # Accept integer CID tokens separated by common delimiters.
    tokens = re.split(r"[,;|\s]+", value)
    if any(not re.fullmatch(r"\d+", t) for t in tokens if t):
        return []

    return sorted(set(
        str(int(t)) for t in tokens if t and int(t) > 0
    ))

def retrieve(cid):
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
        f"compound/cid/{cid}/property/"
        "SMILES,ConnectivitySMILES,InChIKey/JSON"
    )

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PGx-MSc-research/1.0",
            "Accept": "application/json"
        }
    )

    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                req, timeout=30
            ) as response:
                obj = json.load(response)

            props = obj["PropertyTable"]["Properties"]
            if len(props) != 1:
                raise ValueError("Unexpected property count")

            p = props[0]
            if str(p.get("CID")) != cid:
                raise ValueError("Unexpected CID returned")

            return {
                "status": "retrieved",
                "smiles": p.get("SMILES", ""),
                "connectivity_smiles": p.get(
                    "ConnectivitySMILES", ""
                ),
                "inchikey": p.get("InChIKey", ""),
                "url": url,
            }

        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                return {
                    "status": f"http_{exc.code}",
                    "smiles": "",
                    "connectivity_smiles": "",
                    "inchikey": "",
                    "url": url,
                }
            if exc.code not in (429, 500, 502, 503, 504):
                return {
                    "status": f"http_{exc.code}",
                    "smiles": "",
                    "connectivity_smiles": "",
                    "inchikey": "",
                    "url": url,
                }

        except (
            urllib.error.URLError,
            TimeoutError,
            ValueError,
            KeyError
        ):
            pass

        time.sleep(2 ** attempt)

    return {
        "status": "request_failed",
        "smiles": "",
        "connectivity_smiles": "",
        "inchikey": "",
        "url": url,
    }

cid_sets = {
    row["source_id"]: extract_cids(row[CID_COL])
    for _, row in missing.iterrows()
}

all_cids = sorted({
    cid for ids in cid_sets.values() for cid in ids
}, key=int)

print("Missing chemical nodes:", len(missing))
print("Distinct PubChem CIDs:", len(all_cids))
print("Retrieving PubChem properties...")

# Cache each unique CID within this run.
cache = {}

for i, cid in enumerate(all_cids, start=1):
    cache[cid] = retrieve(cid)
    if i % 25 == 0:
        print(f"Processed {i}/{len(all_cids)} CIDs")
    time.sleep(0.25)

records = []

for row in missing.to_dict("records"):
    ids = cid_sets[row["source_id"]]

    result = {
        "node_key": row["node_key"],
        "clinpgx_id": row["source_id"],
        "name": row["Name"],
        "chemical_type": row["Type"],
        "pubchem_cids": "|".join(ids),
        "selected_cid": "",
        "recovered_smiles": "",
        "inchikey": "",
        "fragment_count": "",
        "recovery_status": "",
        "source_database": "PubChem",
    }

    if not ids:
        result["recovery_status"] = "no_usable_cid"

    elif len(ids) != 1:
        result["recovery_status"] = "multiple_cids_review"

    else:
        cid = ids[0]
        result["selected_cid"] = cid
        props = cache[cid]

        if props["status"] != "retrieved":
            result["recovery_status"] = props["status"]

        else:
            smiles = props["smiles"]
            mol = Chem.MolFromSmiles(smiles) if smiles else None

            result["inchikey"] = props["inchikey"]

            if mol is None:
                result["recovery_status"] = "invalid_smiles"

            else:
                canonical = Chem.MolToSmiles(
                    mol, canonical=True, isomericSmiles=True
                )
                fragments = len(Chem.GetMolFrags(mol))

                result["recovered_smiles"] = canonical
                result["fragment_count"] = fragments

                if fragments > 1:
                    result["recovery_status"] = "multifragment_review"

                elif "Drug Class" in [
                    t.strip() for t in row["Type"].split(",")
                ]:
                    result["recovery_status"] = "drug_class_review"

                elif row["Type"].strip() == "Drug" and (
                    "/" in row["Name"]
                    or " + " in row["Name"]
                ):
                    result["recovery_status"] = "combination_review"

                elif mol.GetNumAtoms() > 200:
                    result["recovery_status"] = "large_molecule_review"

                else:
                    result["recovery_status"] = "provisional_recovery"

    records.append(result)

results = pd.DataFrame(records)

# Do not automatically assign one CID to several
# different ClinPGx entities.
accepted = results[
    results["recovery_status"].eq("provisional_recovery")
]

duplicate_cids = set(
    accepted.loc[
        accepted.duplicated("selected_cid", keep=False),
        "selected_cid"
    ]
)

results.loc[
    results["selected_cid"].isin(duplicate_cids),
    "recovery_status"
] = "duplicate_cid_review"

updated = inventory.copy()
updated["pubchem_recovery_cid"] = ""
updated["pubchem_recovery_inchikey"] = ""

accepted = results[
    results["recovery_status"].eq("provisional_recovery")
]

recovery = accepted.set_index("clinpgx_id")

mask = updated["source_id"].isin(recovery.index)

updated.loc[mask, "canonical_smiles"] = (
    updated.loc[mask, "source_id"]
    .map(recovery["recovered_smiles"])
)
updated.loc[mask, "smiles_status"] = "valid"
updated.loc[mask, "num_fragments"] = "1"
updated.loc[mask, "has_multiple_fragments"] = "False"
updated.loc[mask, "smiles_provenance"] = "PubChem_provisional"

updated.loc[mask, "pubchem_recovery_cid"] = (
    updated.loc[mask, "source_id"]
    .map(recovery["selected_cid"])
)
updated.loc[mask, "pubchem_recovery_inchikey"] = (
    updated.loc[mask, "source_id"]
    .map(recovery["inchikey"])
)

OUT.mkdir(parents=True)

results.to_csv(
    OUT / "pubchem_recovery_audit.csv", index=False
)
updated.to_csv(
    OUT / "chemical_inventory_with_recovery.csv",
    index=False
)

(OUT / "pubchem_cid_response_cache.json").write_text(
    json.dumps(cache, indent=2) + "\n"
)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

summary = {
    "rdkit_version": rdBase.rdkitVersion,
    "missing_before": len(missing),
    "distinct_cids_requested": len(all_cids),
    "recovery_status": {
        str(k): int(v)
        for k, v in results["recovery_status"]
        .value_counts().items()
    },
    "provisional_recoveries": int(
        results["recovery_status"]
        .eq("provisional_recovery").sum()
    ),
    "valid_smiles_before": int(
        inventory["smiles_status"].eq("valid").sum()
    ),
    "valid_smiles_after": int(
        updated["smiles_status"].eq("valid").sum()
    ),
    "remaining_missing": int(
        updated["smiles_status"].eq("missing").sum()
    ),
    "source_inventory_sha256": sha256(SOURCE),
    "note": (
        "Exact-CID retrieval; provisional recovery only. "
        "Chemical form, combinations and source "
        "identity require further validation."
    ),
}

(OUT / "manifest.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n=== PUBCHEM SMILES RECOVERY ===")
print(json.dumps(summary, indent=2))
print("\nSUCCESS. No original source or V5 graph modified.")
