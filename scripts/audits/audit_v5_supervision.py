from pathlib import Path
import pandas as pd

ROOT = Path("data/splits/v5_supervision_v1")
SPLITS = Path("data/splits/v5_cold_drug_v1")
GRAPH = Path("artifacts/graphs/clinpgx_string_reactome_ddi_v1")
CONTEXT = Path("artifacts/split_graphs/v5_cold_drug_conservative_v1")
FEATURES = Path("data/processed/v5_molecular_features_v1")
SEEDS = [17, 29, 43, 71, 101]
PARTITIONS = ["train", "validation", "test"]
CATEGORIES = {
    "positive": "associated",
    "explicit_negative": "not associated",
    "ambiguous": "ambiguous",
}

def load(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def check(condition, message):
    if not condition:
        raise AssertionError(message)

nodes = load(GRAPH / "nodes.csv")
node_keys = set(nodes.node_key)
candidates = set(load(ROOT / "candidate_genes.csv").gene_node)
feature_drugs = set(load(FEATURES / "drug_feature_index.csv").node_key)

check(len(candidates) == 1717, "Candidate gene count mismatch")
check(candidates <= node_keys, "Candidate genes missing from graph")
check(len(feature_drugs) == 947, "Molecular feature count mismatch")

reports = []

for seed in SEEDS:
    print(f"\n=== SEED {seed} ===")

    split = load(SPLITS / f"seed_{seed}.csv")
    check(len(split) == 947, "Expected 947 drugs")
    check(split.node_key.is_unique, "Duplicate split drugs")
    check(set(split.node_key) == feature_drugs,
          "Split drugs differ from molecular feature index")

    drug_sets = {
        p: set(split.loc[split["split"] == p, "node_key"])
        for p in PARTITIONS
    }

    for i, p in enumerate(PARTITIONS):
        for q in PARTITIONS[i+1:]:
            check(not (drug_sets[p] & drug_sets[q]),
                  f"Drug overlap: {p} and {q}")

    check(set.union(*drug_sets.values()) == feature_drugs,
          "Incomplete partition coverage")

    group_partitions = split.groupby(
        "structure_group"
    )["split"].nunique()

    check((group_partitions == 1).all(),
          "Molecular structure group crosses partitions")

    all_pairs = []
    counts = {}

    for partition in PARTITIONS:
        for category, expected_label in CATEGORIES.items():
            path = ROOT / f"seed_{seed}" / (
                f"{partition}_{category}.csv"
            )

            df = load(path)

            required = {
                "pair_id", "drug_id", "gene_id",
                "association", "drug_node",
                "gene_node", "partition"
            }

            check(required <= set(df.columns),
                  f"Missing columns: {path}")

            check(df.pair_id.is_unique,
                  f"Duplicate pair IDs in {path}")

            check((df.partition == partition).all(),
                  f"Incorrect partition in {path}")

            check((df.association == expected_label).all(),
                  f"Incorrect labels in {path}")

            check(
                set(df.drug_node) <= drug_sets[partition],
                f"Drug partition violation in {path}"
            )

            check(
                set(df.gene_node) <= candidates,
                f"Non-candidate genes in {path}"
            )

            check(
                (df.drug_node == "Chemical:" + df.drug_id).all(),
                f"Drug identifier mismatch in {path}"
            )

            check(
                (df.gene_node == "Gene:" + df.gene_id).all(),
                f"Gene identifier mismatch in {path}"
            )

            counts[f"{partition}_{category}"] = len(df)

            all_pairs.append(
                df.assign(audit_category=category)
            )

    combined = pd.concat(all_pairs, ignore_index=True)

    check(combined.pair_id.is_unique,
          "Pair ID reused across supervision categories")

    check(
        not combined.duplicated(
            subset=["drug_node", "gene_node"]
        ).any(),
        "Conflicting or repeated drug-gene pairs"
    )

    context_path = (
        CONTEXT / f"seed_{seed}" /
        "training_message_passing_edges.csv"
    )
    edges = load(context_path)

    heldout = (
        drug_sets["validation"] | drug_sets["test"]
    )

    check(
        not edges.node_a.isin(heldout).any()
        and not edges.node_b.isin(heldout).any(),
        "Held-out drug appears in message-passing graph"
    )

    check(
        not edges.is_drug_gene_target_family.eq("True").any(),
        "Target-family edge remains in context graph"
    )

    check(
        edges.node_a.isin(node_keys).all()
        and edges.node_b.isin(node_keys).all(),
        "Context graph contains unknown nodes"
    )

    print("Drug disjointness: PASS")
    print("Structure-group isolation: PASS")
    print("Feature alignment: PASS")
    print("Supervision mapping: PASS")
    print("Label conflicts: NONE")
    print("Held-out context isolation: PASS")

    for p in PARTITIONS:
        print(
            f"{p}: drugs={len(drug_sets[p])}, "
            f"positive={counts[p+'_positive']}, "
            f"negative={counts[p+'_explicit_negative']}, "
            f"ambiguous={counts[p+'_ambiguous']}"
        )

    reports.append({
        "seed": seed,
        "drugs": len(split),
        "supervised_pairs": len(combined),
        "context_edges": len(edges),
        "status": "PASS",
    })

print("\n=== AUDIT SUMMARY ===")
print(pd.DataFrame(reports).to_string(index=False))
print("\nSUCCESS: All V5 supervision integrity checks passed.")
