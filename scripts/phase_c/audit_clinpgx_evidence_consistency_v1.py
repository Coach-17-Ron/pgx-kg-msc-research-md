from pathlib import Path
import json
import pandas as pd

source = Path(
    "artifacts/split_graphs/v5_cold_drug_targetmasked_v1/"
    "seed_17/training_message_passing_edges.csv"
)
out = Path(
    "artifacts/phase_c/"
    "clinpgx_evidence_consistency_seed17_v1.json"
)

edges = pd.read_csv(
    source, dtype=str, keep_default_na=False
)

clin = edges.loc[
    edges["source_database"].eq("ClinPGx")
].copy()

clin["type_a"] = clin["node_a"].str.split(":", n=1).str[0]
clin["type_b"] = clin["node_b"].str.split(":", n=1).str[0]
clin["family"] = clin["type_a"] + "__" + clin["type_b"]
clin["status"] = clin["Association"].str.strip().str.lower()

families = [
    "Disease__Gene",
    "Gene__Gene",
    "Gene__Variant",
    "Gene__Haplotype",
    "Disease__Variant",
    "Disease__Haplotype"
]

results = {}

print("=== CLINPGX EVIDENCE CONSISTENCY ===")

for family in families:
    sub = clin.loc[clin["family"].eq(family)].copy()

    grouped = sub.groupby(["node_a", "node_b"], sort=False)

    status_counts = grouped["status"].nunique()
    conflicting = status_counts[status_counts > 1]

    duplicated = grouped.size()
    multi_evidence = duplicated[duplicated > 1]

    status_sets = grouped["status"].agg(
        lambda s: tuple(sorted(set(s)))
    )

    pattern_counts = status_sets.value_counts().to_dict()
    pattern_counts = {
        "|".join(statuses): int(count)
        for statuses, count in pattern_counts.items()
    }

    results[family] = {
        "edges": int(len(sub)),
        "unique_endpoint_pairs": int(len(status_counts)),
        "pairs_with_multiple_evidence_edges": int(len(multi_evidence)),
        "pairs_with_conflicting_states": int(len(conflicting)),
        "association_state_patterns": pattern_counts
    }

    print(f"\n{family}")
    print("Evidence edges:", len(sub))
    print("Unique endpoint pairs:", len(status_counts))
    print("Pairs with multiple evidence edges:", len(multi_evidence))
    print("Pairs with conflicting states:", len(conflicting))
    print("Association-state patterns:", pattern_counts)

out.write_text(json.dumps({
    "audit": "clinpgx_evidence_consistency_v1",
    "seed": 17,
    "scope": "Retained nonchemical ClinPGx relationships",
    "test_supervision_accessed": False,
    "families": results
}, indent=2) + "\n")

print("\nSaved:", out)
print("SUCCESS: Evidence consistency audited.")
