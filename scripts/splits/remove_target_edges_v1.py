from pathlib import Path
import json
import pandas as pd

INPUT = Path("artifacts/split_graphs/v5_cold_drug_v1")
OUTPUT = Path("artifacts/split_graphs/v5_cold_drug_targetmasked_v1")
MASTER = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")

if OUTPUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

nodes = pd.read_csv(
    MASTER / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

type_map = dict(zip(nodes["node_key"], nodes["node_type"]))

OUTPUT.mkdir(parents=True)

reports = []

for seed in [17, 29, 43, 71, 101]:
    source = INPUT / f"seed_{seed}" / "training_context_edges.csv"

    edges = pd.read_csv(
        source, dtype=str, keep_default_na=False
    )

    a_types = edges["node_a"].map(type_map)
    b_types = edges["node_b"].map(type_map)

    assert a_types.notna().all()
    assert b_types.notna().all()

    is_chemical_gene = (
        (
            a_types.eq("Chemical")
            & b_types.eq("Gene")
        )
        |
        (
            a_types.eq("Gene")
            & b_types.eq("Chemical")
        )
    )

    # Conservative first experiment:
    # remove every chemical-gene relation from the
    # message-passing graph, not only positives.
    remove = (
        edges["source_database"].eq("ClinPGx")
        & is_chemical_gene
    )

    removed = edges.loc[remove].copy()
    retained = edges.loc[~remove].copy()

    # Verify every ClinPGx chemical-gene edge is absent.
    remaining_types_a = retained["node_a"].map(type_map)
    remaining_types_b = retained["node_b"].map(type_map)

    remaining_target_family = (
        retained["source_database"].eq("ClinPGx")
        & (
            (
                remaining_types_a.eq("Chemical")
                & remaining_types_b.eq("Gene")
            )
            |
            (
                remaining_types_a.eq("Gene")
                & remaining_types_b.eq("Chemical")
            )
        )
    )

    assert not remaining_target_family.any()
    assert len(retained) + len(removed) == len(edges)

    seed_dir = OUTPUT / f"seed_{seed}"
    seed_dir.mkdir()

    retained.to_csv(
        seed_dir / "training_message_passing_edges.csv",
        index=False
    )

    report = {
        "seed": seed,
        "input_edges": len(edges),
        "removed_clinpgx_chemical_gene_edges": len(removed),
        "final_message_passing_edges": len(retained),
        "remaining_clinpgx_chemical_gene_edges": 0,
        "note": (
            "All ClinPGx chemical-gene target-family "
            "edges excluded from message passing. "
            "Separate drug-disjoint supervision and "
            "feature provenance checks are still required."
        )
    }

    (seed_dir / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    reports.append(report)

summary = pd.DataFrame(reports)

summary.to_csv(
    OUTPUT / "summary.csv",
    index=False
)

print("\n=== TARGET-MASKED TRAINING CONTEXT ===")
print(summary.to_string(index=False))
print("\nSUCCESS: Target-family edges removed.")
