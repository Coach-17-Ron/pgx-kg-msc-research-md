from pathlib import Path
import pandas as pd
import json

ROOT = Path(
    "artifacts/split_graphs/"
    "v5_cold_drug_targetmasked_v1"
)
SEEDS = [17, 29, 43, 71, 101]

results = {}

for seed in SEEDS:
    path = (
        ROOT / f"seed_{seed}" /
        "training_message_passing_edges.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    edges = pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

    required = {
        "node_a", "node_b",
        "source_database", "source_relation",
        "edge_id"
    }
    assert required.issubset(edges.columns)

    clin = edges.loc[
        edges["source_database"].eq("ClinPGx")
    ].copy()

    clin["type_a"] = clin["node_a"].str.split(
        ":", n=1
    ).str[0]

    clin["type_b"] = clin["node_b"].str.split(
        ":", n=1
    ).str[0]

    target = (
        (clin.type_a.eq("Chemical") &
         clin.type_b.eq("Gene"))
        |
        (clin.type_a.eq("Gene") &
         clin.type_b.eq("Chemical"))
    )

    assert not target.any(), (
        f"Seed {seed}: target-family edges remain"
    )

    clin["family"] = (
        clin["type_a"] + "__" + clin["type_b"]
    )

    print(f"\n=== SEED {seed}: RETAINED CLINPGX ===")
    print("ClinPGx edges:", len(clin))
    print("Target-family edges:", int(target.sum()))

    print("\nRelation families:")
    print(clin["family"].value_counts().to_string())

    if "source_edge_id" in clin.columns:
        missing = clin["source_edge_id"].eq("").sum()
        print("\nMissing original source-edge IDs:", missing)

    if "first_source_row" in clin.columns:
        missing_rows = clin["first_source_row"].eq("").sum()
        print("Missing source-row references:", missing_rows)

    for column in ("Evidence", "Association", "PMIDs"):
        if column in clin.columns:
            present = int(
                clin[column].str.strip().ne("").sum()
            )
            print(f"Nonempty {column}: {present}")

    results[str(seed)] = {
        "retained_clinpgx_edges": len(clin),
        "target_family_edges": int(target.sum()),
        "relation_families": (
            clin["family"].value_counts().to_dict()
        ),
        "original_edge_id_missing": (
            int(clin["source_edge_id"].eq("").sum())
            if "source_edge_id" in clin.columns
            else None
        ),
        "source_row_missing": (
            int(clin["first_source_row"].eq("").sum())
            if "first_source_row" in clin.columns
            else None
        )
    }

out = Path(
    "artifacts/phase_c/"
    "clinpgx_retained_provenance_audit_v1.json"
)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2) + "\n")

print("\nSaved:", out)
print("No validation/test supervision files accessed.")
print("SUCCESS: Retained ClinPGx provenance audited.")
