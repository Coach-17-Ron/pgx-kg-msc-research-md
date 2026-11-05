from pathlib import Path
import hashlib
import json
import pandas as pd

GRAPH = Path(
    "artifacts/graphs/clinpgx_string_reactome_ddi_v1"
)
SPLITS = Path("data/splits/v5_cold_drug_v1")
OUT = Path("artifacts/split_graphs/v5_cold_drug_v1")

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing output: {OUT}"
    )

nodes = pd.read_csv(
    GRAPH / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

edges = pd.read_csv(
    GRAPH / "edges.csv",
    dtype=str,
    keep_default_na=False
)

assert nodes["node_key"].is_unique
assert edges["edge_id"].is_unique

node_set = set(nodes["node_key"])

assert len(nodes) == 12427
assert len(edges) == 122875

OUT.mkdir(parents=True)

reports = []

for seed in [17, 29, 43, 71, 101]:

    split = pd.read_csv(
        SPLITS / f"seed_{seed}.csv",
        dtype=str,
        keep_default_na=False
    )

    assert split["node_key"].is_unique
    assert set(split["node_key"]).issubset(node_set)

    held_out = set(
        split.loc[
            split["split"].isin(["validation", "test"]),
            "node_key"
        ]
    )

    training_drugs = set(
        split.loc[
            split["split"].eq("train"),
            "node_key"
        ]
    )

    assert held_out.isdisjoint(training_drugs)

    # Exclude every edge incident to a validation/test
    # chemical, regardless of source or relation family.
    masked = (
        edges["node_a"].isin(held_out)
        | edges["node_b"].isin(held_out)
    )

    removed = edges.loc[masked].copy()
    retained = edges.loc[~masked].copy()

    assert not retained["node_a"].isin(held_out).any()
    assert not retained["node_b"].isin(held_out).any()

    assert len(removed) + len(retained) == len(edges)

    seed_dir = OUT / f"seed_{seed}"
    seed_dir.mkdir()

    retained.to_csv(
        seed_dir / "training_context_edges.csv",
        index=False
    )

    # Audit metadata only: do not export held-out
    # evidence into the model's training directory.
    source_counts = {
        str(k): int(v)
        for k, v in removed[
            "source_database"
        ].value_counts().items()
    }

    report = {
        "seed": seed,
        "train_drugs": len(training_drugs),
        "held_out_drugs": len(held_out),
        "validation_drugs": int(
            split["split"].eq("validation").sum()
        ),
        "test_drugs": int(
            split["split"].eq("test").sum()
        ),
        "original_edges": len(edges),
        "removed_edges": len(removed),
        "retained_edges": len(retained),
        "removed_by_source": source_counts,
        "held_out_incident_edges_remaining": 0,
        "warning": (
            "This masks validation/test drug context. "
            "Training target edges still require "
            "separate supervision/message-passing "
            "controls. The output is not yet a "
            "complete leakage-safe training dataset."
        )
    }

    (seed_dir / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    reports.append(report)

summary = pd.DataFrame([
    {
        "seed": r["seed"],
        "train_drugs": r["train_drugs"],
        "validation_drugs": r["validation_drugs"],
        "test_drugs": r["test_drugs"],
        "removed_edges": r["removed_edges"],
        "retained_edges": r["retained_edges"],
    }
    for r in reports
])

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

print("\n=== V5 HELD-OUT DRUG EDGE MASKING ===")
print(summary.to_string(index=False))

print(
    "\nSUCCESS: Split-specific graph views created."
)
print(
    "WARNING: Additional train-target masking "
    "and feature audits are still required."
)
