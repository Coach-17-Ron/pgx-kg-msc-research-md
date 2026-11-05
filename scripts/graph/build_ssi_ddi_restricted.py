from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pandas as pd

ROOT = Path("data/raw/ssi_ddi/source/data")
IDENTITY = Path("reports/ssi_ddi_validation/drug_identity_review.csv")
GRAPH = Path("artifacts/graphs/clinpgx_string_reactome_v1")
OUT = Path("artifacts/graphs/ssi_ddi_restricted_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

identity = pd.read_csv(
    IDENTITY, dtype=str, keep_default_na=False
)

identity = identity[
    identity["identity_status"] == "drugbank_id_confirmed"
].copy()

assert len(identity) == 507
assert identity["drug_id"].is_unique
assert identity["PharmGKB Accession Id"].is_unique

nodes = pd.read_csv(
    GRAPH / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

node_keys = set(nodes["node_key"])

drug_map = dict(zip(
    identity["drug_id"],
    "Chemical:" + identity["PharmGKB Accession Id"]
))

assert set(drug_map.values()).issubset(node_keys)

ddi = pd.read_csv(
    ROOT / "ddis.csv",
    dtype=str,
    keep_default_na=False
)

types = pd.read_csv(
    ROOT / "Interaction_information.csv",
    dtype=str,
    keep_default_na=False
)

types["type"] = types["Interaction type"].str.strip()

assert types["type"].is_unique

type_description = dict(zip(
    types["type"],
    types["Description"]
))

valid = ddi[
    ddi["d1"].isin(drug_map)
    & ddi["d2"].isin(drug_map)
    & ddi["type"].isin(type_description)
].copy()

valid["source_node"] = valid["d1"].map(drug_map)
valid["target_node"] = valid["d2"].map(drug_map)

valid["interaction_description"] = (
    valid["type"].map(type_description)
)

# Preserve directional source ordering and type.
assert valid[[
    "d1", "d2", "type"
]].duplicated().sum() == 0

assert valid["source_node"].isin(node_keys).all()
assert valid["target_node"].isin(node_keys).all()
assert valid["interaction_description"].ne("").all()

# Generate stable source-specific IDs.
def record_id(d1, d2, relation):
    payload = json.dumps(
        ["SSI-DDI", d1, d2, relation],
        separators=(",", ":"),
    )
    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

valid["edge_id"] = [
    record_id(d1, d2, typ)
    for d1, d2, typ in zip(
        valid["d1"], valid["d2"], valid["type"]
    )
]

assert valid["edge_id"].is_unique

valid["source_database"] = "SSI-DDI"
valid["relation_family"] = "Chemical__Chemical"
valid["relation_type"] = (
    "ddi_type_" + valid["type"]
)

# Retain the SSI-DDI paper's original split as
# provenance only. It is not our PGx train/test split.
output_columns = [
    "edge_id",
    "source_node",
    "target_node",
    "d1", "d2", "type",
    "relation_family", "relation_type",
    "interaction_description",
    "source_database", "split",
]

OUT.mkdir(parents=True)

valid[output_columns].to_csv(
    OUT / "ssi_ddi_edges.csv",
    index=False
)

identity.to_csv(
    OUT / "confirmed_drug_mapping.csv",
    index=False
)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()

manifest = {
    "layer": "ssi_ddi_restricted_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "drugbank_confirmed_drugs": len(identity),
    "mapped_interaction_edges": len(valid),
    "drugs_with_retained_ddi_edges": len(
        set(valid["d1"]) | set(valid["d2"])
    ),
    "interaction_types": valid["type"].nunique(),
    "type_0_excluded": True,
    "identity_policy": (
        "Exact canonical SMILES candidate plus "
        "matching DrugBank identifier in ClinPGx "
        "cross-references"
    ),
    "source_repository_commit": (
        "23e958f65f59f689edea8d68a38f944c6d18dc96"
    ),
    "ddi_edges_sha256": digest(
        OUT / "ssi_ddi_edges.csv"
    ),
    "warning": (
        "Source-specific DDI evidence only. "
        "Not a leakage-safe model training graph. "
        "Original SSI-DDI split retained solely as provenance."
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== RESTRICTED SSI-DDI LAYER ===")
print("Confirmed drug mappings:", len(identity))
print("Retained DDI edges:", len(valid))
print("Drugs represented in retained DDIs:",
      manifest["drugs_with_retained_ddi_edges"])
print("Interaction types:", valid["type"].nunique())
print("Type 0 excluded:", True)
print("Output:", OUT)
print("\nSUCCESS: Restricted SSI-DDI layer built.")
