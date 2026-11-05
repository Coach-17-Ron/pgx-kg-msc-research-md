from pathlib import Path
import json
import pandas as pd

BASE = Path("artifacts/split_graphs")
SRC = BASE / "v5_cold_drug_targetmasked_v1"
OUT = BASE / "v5_cold_drug_conservative_v1"
SPLITS = Path("data/splits/v5_cold_drug_v1")
MASTER = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

nodes = pd.read_csv(
    MASTER / "nodes.csv", dtype=str, keep_default_na=False
)
types = dict(zip(nodes.node_key, nodes.node_type))

reports = []
OUT.mkdir(parents=True)

for seed in [17, 29, 43, 71, 101]:
    edges = pd.read_csv(
        SRC / f"seed_{seed}" / "training_message_passing_edges.csv",
        dtype=str, keep_default_na=False
    )
    split = pd.read_csv(
        SPLITS / f"seed_{seed}.csv",
        dtype=str, keep_default_na=False
    )

    a = edges.node_a.map(types)
    b = edges.node_b.map(types)

    assert a.notna().all() and b.notna().all()

    chemical_variant_or_haplotype = (
        (
            a.eq("Chemical")
            & b.isin(["Variant", "Haplotype"])
        )
        |
        (
            b.eq("Chemical")
            & a.isin(["Variant", "Haplotype"])
        )
    )

    remove = (
        edges.source_database.eq("ClinPGx")
        & chemical_variant_or_haplotype
    )

    retained = edges.loc[~remove].copy()

    heldout = set(
        split.loc[
            split["split"].isin(["validation", "test"]),
            "node_key"
        ]
    )

    assert not retained.node_a.isin(heldout).any()
    assert not retained.node_b.isin(heldout).any()
    assert not (
        retained.source_database.eq("ClinPGx")
        & chemical_variant_or_haplotype.loc[retained.index]
    ).any()
    assert retained.edge_id.is_unique

    folder = OUT / f"seed_{seed}"
    folder.mkdir()

    retained.to_csv(
        folder / "training_message_passing_edges.csv",
        index=False
    )

    reports.append({
        "seed": seed,
        "input_edges": len(edges),
        "additional_edges_removed": int(remove.sum()),
        "remaining_edges": len(retained),
        "heldout_drug_edges_remaining": 0,
        "removed_families": (
            "ClinPGx Chemical__Variant and Chemical__Haplotype"
        )
    })

pd.DataFrame(reports).to_csv(
    OUT / "summary.csv", index=False
)

(OUT / "manifest.json").write_text(
    json.dumps({
        "version": "v5_cold_drug_conservative_v1",
        "source": str(SRC),
        "seeds": [17, 29, 43, 71, 101],
        "status": "experimental_ablation",
        "note": (
            "Conservative context is not proof of zero leakage. "
            "All models must use the same supervised labels."
        )
    }, indent=2) + "\n"
)

print("\n=== CONSERVATIVE CONTEXT GRAPHS ===")
print(pd.DataFrame(reports).to_string(index=False))
print("\nSUCCESS: Conservative graph views constructed.")
