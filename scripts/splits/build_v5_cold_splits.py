from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

SOURCE = Path(
    "data/processed/v5_molecular_features_v1/"
    "drug_feature_index.csv"
)
LABELS = Path(
    "data/processed/clinpgx_v1/drug_gene_labels.csv"
)
OUT = Path("data/splits/v5_cold_drug_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

drugs = pd.read_csv(
    SOURCE, dtype=str, keep_default_na=False
)
labels = pd.read_csv(
    LABELS, dtype=str, keep_default_na=False
)

assert len(drugs) == 947
assert drugs.node_key.is_unique
assert drugs.structure_group.ne("").all()
assert labels[["drug_id", "gene_id"]].duplicated().sum() == 0

positive = labels[
    labels.association.eq("associated")
].groupby("drug_id").size()

drugs["n_positive"] = (
    drugs.clinpgx_id.map(positive).fillna(0).astype(int)
)
assert drugs.n_positive.gt(0).all()

# All representations with the same exact structure
# must stay in the same partition.
groups = (
    drugs.groupby("structure_group", as_index=False)
    .agg(
        n_drugs=("node_key", "size"),
        positive_pairs=("n_positive", "sum"),
    )
)

def label_bin(n):
    if n <= 1:
        return "1"
    if n <= 3:
        return "2-3"
    if n <= 10:
        return "4-10"
    return "11+"

groups["target_bin"] = groups.positive_pairs.map(label_bin)

OUT.mkdir(parents=True)

summaries = []

for seed in [17, 29, 43, 71, 101]:
    rng = np.random.default_rng(seed)
    assignment = {}

    # Stratify groups approximately by positive-label
    # density, while keeping all structures intact.
    for bin_name, sub in groups.groupby("target_bin"):
        keys = sub.structure_group.to_numpy().copy()
        rng.shuffle(keys)

        n = len(keys)
        n_train = int(round(0.8 * n))
        n_val = int(round(0.1 * n))

        # Guard against oversized allocations.
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)

        for key in keys[:n_train]:
            assignment[key] = "train"
        for key in keys[n_train:n_train + n_val]:
            assignment[key] = "validation"
        for key in keys[n_train + n_val:]:
            assignment[key] = "test"

    split = drugs.copy()
    split["split"] = split.structure_group.map(assignment)

    assert split["split"].notna().all()

    # No drug or molecular structure can cross splits.
    assert split.node_key.is_unique
    assert (
        split.groupby("structure_group")["split"]
        .nunique().max()
    ) == 1

    assert set(split["split"]) == {
        "train", "validation", "test"
    }

    split = split.sort_values("node_key")
    split.to_csv(
        OUT / f"seed_{seed}.csv",
        index=False
    )

    for partition, part in split.groupby("split"):
        summaries.append({
            "seed": seed,
            "split": partition,
            "drugs": len(part),
            "structure_groups": part.structure_group.nunique(),
            "positive_pairs": int(part.n_positive.sum()),
            "newly_recovered": int(
                part.newly_recovered.str.lower().eq("true").sum()
            ),
            "median_positive_per_drug": float(
                part.n_positive.median()
            ),
        })

summary = pd.DataFrame(summaries)
summary.to_csv(OUT / "split_summary.csv", index=False)

manifest = {
    "cohort": "v5_molecular_features_v1",
    "n_drugs": len(drugs),
    "n_structure_groups": len(groups),
    "seeds": [17, 29, 43, 71, 101],
    "target_proportions": {
        "train": 0.8,
        "validation": 0.1,
        "test": 0.1
    },
    "splitting_unit": "exact canonical molecular structure",
    "status": "provisional",
    "warnings": [
        "Recovered structures require final chemical identity review.",
        "Splits are grouped but not scaffold-disjoint.",
        "Drug-disjoint splits alone do not eliminate graph leakage.",
        "Unknown drug-gene relationships are not explicit negatives.",
        "Source association labels must remain hidden from validation/test message passing."
    ]
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== PROVISIONAL COLD-DRUG SPLITS ===")
print(summary.to_string(index=False))
print("\nSUCCESS: Five grouped splits created.")
