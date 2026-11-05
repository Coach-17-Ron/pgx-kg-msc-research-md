from pathlib import Path
import pandas as pd
import json

ROOT = Path("artifacts")
SOURCE = (
    ROOT / "split_graphs/v5_cold_drug_targetmasked_v1"
    / "seed_17/training_message_passing_edges.csv"
)
NODES = (
    ROOT / "graphs/clinpgx_string_reactome_ddi_v1/nodes.csv"
)
OUT = ROOT / "phase_c/phenotype_evidence_v1.json"

cases = {
    "ketanserin_ABCB1": "Gene:PA267",
    "quinapril_ACE": "Gene:PA139",
    "iloperidone_EPM2A": "Gene:PA27832",
}

edges = pd.read_csv(
    SOURCE, dtype=str, keep_default_na=False
)
nodes = pd.read_csv(
    NODES, dtype=str, keep_default_na=False
)

names = dict(zip(
    nodes["node_key"], nodes["display_name"]
))

def record(row):
    return {
        "node_a": row["node_a"],
        "node_a_name": names.get(row["node_a"], ""),
        "node_b": row["node_b"],
        "node_b_name": names.get(row["node_b"], ""),
        "source": row.get("source_database", ""),
        "relation": row.get("source_relation", ""),
        "association": row.get("Association", ""),
        "evidence": row.get("Evidence", ""),
        "pmids": row.get("PMIDs", ""),
        "source_edge_id": row.get("source_edge_id", ""),
    }

output = {}

print("=== OBJECTIVE 4: CURATED GENE EVIDENCE ===")

for case, gene in cases.items():
    assert gene in names, gene

    incident = edges.loc[
        edges.node_a.eq(gene) |
        edges.node_b.eq(gene)
    ].copy()

    incident["other"] = incident.apply(
        lambda r: (
            r.node_b if r.node_a == gene else r.node_a
        ),
        axis=1
    )
    incident["other_type"] = (
        incident["other"].str.split(":", n=1).str[0]
    )

    summary = incident.groupby(
        ["source_database", "other_type"]
    ).size().to_dict()

    sections = {}
    for typ in ("Disease", "Variant", "Haplotype", "Pathway"):
        subset = incident.loc[
            incident.other_type.eq(typ)
        ]
        # Preserve records for later review, without
        # implying that every edge is a causal link.
        sections[typ] = [
            record(r)
            for _, r in subset.iterrows()
        ]

    output[case] = {
        "gene": gene,
        "gene_name": names[gene],
        "incident_edges": len(incident),
        "counts": {
            f"{source}|{typ}": int(n)
            for (source, typ), n in summary.items()
        },
        "relationships": sections
    }

    print(f"\n{case}")
    print("Gene:", names[gene])
    print("Total incident edges:", len(incident))
    print("Evidence by source and neighbour type:")
    for (source, typ), n in sorted(summary.items()):
        print(f"  {source:12s} {typ:12s} {n}")

    for typ in ("Disease", "Variant", "Haplotype", "Pathway"):
        records = sections[typ]
        print(f"\n  {typ} examples ({len(records)} total):")
        for r in records[:5]:
            other = (
                r["node_b_name"]
                if r["node_a"] == gene
                else r["node_a_name"]
            )
            print(
                f"    {other[:65]} | "
                f"{r['source']} | "
                f"{r['association']}"
            )

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing report: {OUT}"
    )

OUT.write_text(json.dumps({
    "objective": 4,
    "scope": "Seed-17 training-context biological evidence",
    "cases": output,
    "limitations": [
        "Disease associations do not establish drug-response phenotypes",
        "Variant and haplotype links require variant-specific interpretation",
        "Held-out drug edges are deliberately absent",
        "External literature validation is still required"
    ],
    "test_supervision_accessed": False
}, indent=2) + "\n")

print("\nSaved:", OUT)
print("No test supervision accessed.")
print("SUCCESS: Curated evidence extracted.")
