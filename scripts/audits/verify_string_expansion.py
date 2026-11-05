from pathlib import Path
import json
import hashlib
import pandas as pd

STRING_DIR = Path("artifacts/graphs/string_restricted_v1")
CORE_DIR = Path("artifacts/graphs/clinpgx_core_v1")

string = pd.read_csv(
    STRING_DIR / "string_gene_edges.csv",
    dtype={"node_a": str, "node_b": str},
)

core = pd.read_csv(
    CORE_DIR / "edges.csv",
    dtype=str,
    keep_default_na=False,
)

core_gg = core.loc[
    core["relation_family"].eq("Gene__Gene"),
    ["node_a", "node_b"]
].drop_duplicates()

string_pairs = set(zip(string["node_a"], string["node_b"]))
core_pairs = set(zip(core_gg["node_a"], core_gg["node_b"]))

assert len(string_pairs) == len(string), (
    "Duplicate STRING gene pairs detected"
)
assert len(core_pairs) == len(core_gg), (
    "Duplicate ClinPGx gene pairs detected"
)

assert all(a < b for a, b in string_pairs), (
    "Noncanonical STRING endpoint order"
)
assert all(a <= b for a, b in core_pairs), (
    "Noncanonical ClinPGx endpoint order"
)

overlap = string_pairs & core_pairs
new_pairs = string_pairs - core_pairs
union = string_pairs | core_pairs

assert len(string_pairs) == len(overlap) + len(new_pairs)
assert len(union) == len(core_pairs) + len(new_pairs)
assert len(new_pairs) >= 0

print("\n=== VERIFIED STRING EXPANSION ===")
print("Core gene-gene pairs:", len(core_pairs))
print("STRING gene-gene pairs:", len(string_pairs))
print("Overlapping pairs:", len(overlap))
print("New STRING gene-gene pairs:", len(new_pairs))
print("Combined distinct gene-gene pairs:", len(union))

manifest_path = STRING_DIR / "network_manifest.json"
manifest = json.loads(manifest_path.read_text())

# Preserve the original incorrect report for auditability.
original_path = STRING_DIR / "network_manifest_original.json"

if not original_path.exists():
    original_path.write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

manifest.update({
    "core_gene_gene_pairs": len(core_pairs),
    "overlap_with_core": len(overlap),
    "new_gene_pairs": len(new_pairs),
    "union_gene_pairs": len(union),
    "overlap_audit": "independently_recomputed",
})

manifest_path.write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\nCorrected manifest:", manifest_path)
print("Original manifest:", original_path)
print("\nAUDIT PASSED")
