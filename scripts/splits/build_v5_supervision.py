from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path("data/processed/clinpgx_v1")
GRAPH = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
OUT = Path("data/splits/v5_supervision_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite: {OUT}")

labels = pd.read_csv(
    ROOT / "drug_gene_labels.csv",
    dtype=str,
    keep_default_na=False
)

nodes = pd.read_csv(
    GRAPH / "nodes.csv",
    dtype=str,
    keep_default_na=False
)

assert labels[["drug_id", "gene_id"]].duplicated().sum() == 0

valid_classes = {
    "associated",
    "not associated",
    "ambiguous",
}
assert set(labels["association"]).issubset(valid_classes)

labels["drug_node"] = "Chemical:" + labels["drug_id"]
labels["gene_node"] = "Gene:" + labels["gene_id"]

node_keys = set(nodes.node_key)
assert set(labels.drug_node).issubset(node_keys)
assert set(labels.gene_node).issubset(node_keys)

# Keep the original ClinPGx gene universe, not
# the 2,838 externally added STRING genes.
candidate_genes = sorted(
    nodes.loc[
        nodes.node_key.str.startswith("Gene:"),
        "node_key"
    ].tolist()
)

assert len(candidate_genes) == 1717

OUT.mkdir(parents=True)

pd.DataFrame({
    "gene_node": candidate_genes
}).to_csv(
    OUT / "candidate_genes.csv",
    index=False
)

summaries = []

for seed in [17, 29, 43, 71, 101]:
    split = pd.read_csv(
        SPLITS / f"seed_{seed}.csv",
        dtype=str,
        keep_default_na=False
    )

    assert split.node_key.is_unique

    assignment = dict(zip(
        split.node_key,
        split["split"]
    ))

    # Retain labels only for the eligible molecular
    # drug cohort. Other graph chemicals remain context.
    relevant = labels[
        labels.drug_node.isin(assignment)
    ].copy()

    relevant["partition"] = (
        relevant.drug_node.map(assignment)
    )

    assert relevant.partition.notna().all()

    seed_dir = OUT / f"seed_{seed}"
    seed_dir.mkdir()

    for partition in ["train", "validation", "test"]:
        part = relevant[
            relevant.partition.eq(partition)
        ].copy()

        # Positive, explicit negative and ambiguous
        # labels are saved separately.
        for association, filename in [
            ("associated", "positive.csv"),
            ("not associated", "explicit_negative.csv"),
            ("ambiguous", "ambiguous.csv"),
        ]:
            sub = part[
                part.association.eq(association)
            ].copy()

            sub.to_csv(
                seed_dir / f"{partition}_{filename}",
                index=False
            )

        positive_count = int(
            part.association.eq("associated").sum()
        )

        summaries.append({
            "seed": seed,
            "partition": partition,
            "drugs": int(
                split["split"].eq(partition).sum()
            ),
            "positive_pairs": positive_count,
            "explicit_negative_pairs": int(
                part.association.eq("not associated").sum()
            ),
            "ambiguous_pairs": int(
                part.association.eq("ambiguous").sum()
            ),
            "distinct_positive_genes": int(
                part.loc[
                    part.association.eq("associated"),
                    "gene_node"
                ].nunique()
            ),
        })

summary = pd.DataFrame(summaries)
summary.to_csv(
    OUT / "supervision_summary.csv",
    index=False
)

manifest = {
    "version": "v5_supervision_v1",
    "candidate_gene_count": len(candidate_genes),
    "seeds": [17, 29, 43, 71, 101],
    "splitting_unit": "drug molecular structure group",
    "positive_label": "associated",
    "explicit_negative_label": "not associated",
    "excluded_label": "ambiguous",
    "unknown_pair_policy": (
        "Unknown is not negative. No synthetic "
        "negative labels generated in this stage."
    ),
    "ranking_policy": (
        "Original ClinPGx gene universe. Define "
        "filtered ranking and any eligibility "
        "restrictions before evaluation."
    ),
    "warning": (
        "Supervision dataset only. Provisional recovered "
        "structures and indirect evidence leakage "
        "still require review."
    ),
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== V5 DRUG-GENE SUPERVISION ===")
print("Candidate genes:", len(candidate_genes))
print(summary.to_string(index=False))
print("\nSUCCESS: Three-part supervision datasets built.")
