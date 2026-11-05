from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "artifacts/phase_c/objective4_curated_universe_audit_v2"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]
CASES = {
    "Ketanserin-ABCB1": ("ketanserin", "abcb1"),
    "Quinapril-ACE": ("quinapril", "ace"),
    "Iloperidone-EPM2A": ("iloperidone", "epm2a"),
}

def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())

def key_from_record(row):
    d = str(row.get("drug_node", "")).strip()
    g = str(row.get("gene_node", "")).strip()
    if d.startswith("Chemical:") and g.startswith("Gene:"):
        return d.split(":", 1)[1], g.split(":", 1)[1]
    return None

# 1. Authoritative complete curated evidence universe
label_path = ROOT / "data/processed/clinpgx_v1/drug_gene_labels.csv"
labels = pd.read_csv(
    label_path, dtype=str, keep_default_na=False
)

required = {"drug_id", "gene_id", "association"}
assert required <= set(labels.columns)

assert not labels.duplicated(["drug_id", "gene_id"]).any()
assert set(labels.association) <= {
    "associated", "not associated", "ambiguous"
}

labels_index = labels.set_index(["drug_id", "gene_id"])

print("\n=== COMPLETE CURATED LABELS ===")
print("Total unique curated pairs:", len(labels))
print(labels.association.value_counts().to_string())

# 2. Resolve existing three examples from original records
sources = [
    ROOT / "artifacts/phase_c/cross_model_case_explanations_graph_run_v1.csv",
    ROOT / "artifacts/phase_c/cross_model_case_explanations_v1.csv",
    ROOT / "artifacts/phase_c/dissertation_outputs_final_v1/tables/"
           "O4_Table1_Selected_Drug_Gene_Rankings.csv",
]

case_keys = {name: set() for name in CASES}

for path in sources:
    if not path.is_file():
        print("MISSING SOURCE:", path)
        continue

    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    label_col = next(
        (c for c in ("case", "selection", "case_id")
         if c in df.columns), None
    )
    if not label_col:
        continue

    for name, (drug, gene) in CASES.items():
        for _, row in df.iterrows():
            text = norm(row[label_col])
            if drug in text and gene in text:
                key = key_from_record(row)
                if key:
                    case_keys[name].add(key)

rows = []

for name, keys in case_keys.items():
    print("\n=== CASE:", name, "===")

    if len(keys) != 1:
        print("Identifier status: UNRESOLVED")
        print("Candidate identifier pairs:", sorted(keys))
        rows.append({
            "Case": name,
            "Drug ID": "",
            "Gene ID": "",
            "Curated state": "IDENTIFIERS_UNRESOLVED",
            "Seed": "",
            "Supervision partition": "",
        })
        continue

    drug_id, gene_id = next(iter(keys))
    key = (drug_id, gene_id)

    if key in labels_index.index:
        state = labels_index.loc[key, "association"]
        print("Curated state:", state)
    else:
        state = "ABSENT_FROM_CURATED_LABELS"
        print("Curated state: ABSENT FROM COMPLETE LABELS")

    for seed in SEEDS:
        partitions = []

        for split in ("train", "validation", "test"):
            path = (
                ROOT / "data/splits/v5_supervision_v1"
                / f"seed_{seed}/{split}_positive.csv"
            )
            df = pd.read_csv(
                path,
                usecols=["drug_id", "gene_id"],
                dtype=str
            )

            matched = (
                df.drug_id.eq(drug_id)
                & df.gene_id.eq(gene_id)
            )

            if matched.any():
                partitions.append(split)

        assert len(partitions) <= 1

        part = (
            partitions[0]
            if partitions
            else "NOT_IN_ASSOCIATED_POSITIVES"
        )

        rows.append({
            "Case": name,
            "Drug ID": drug_id,
            "Gene ID": gene_id,
            "Curated state": state,
            "Seed": seed,
            "Supervision partition": part,
        })

        print(f"Seed {seed}: {part}")

result = pd.DataFrame(rows)
result.to_csv(
    OUT / "O4_Three_Case_Curated_Status.csv",
    index=False
)

# 3. Inspect inference implementation without executing it.
print("\n=== INFERENCE IMPLEMENTATION ===")

for filename in [
    "scripts/phase_c/select_cross_model_cases_v1.py",
    "scripts/phase_c/explain_cross_model_cases_v1.py",
]:
    path = ROOT / filename
    if not path.exists():
        continue

    print("\nFILE:", filename)
    lines = path.read_text(errors="replace").splitlines()
    matches = set()

    needles = [
        "torch.load", "load_state_dict", "model.eval",
        "torch.no_grad", "argsort", "score",
        "candidate", "validation", "gene",
        "rank", "checkpoint",
    ]

    for i, line in enumerate(lines):
        if any(s in line.lower() for s in needles):
            for j in range(
                max(0, i-2),
                min(len(lines), i+3)
            ):
                matches.add(j)

    for j in sorted(matches):
        print(f"{j+1:04d}: {lines[j]}")

print("\n=== AUDIT COMPLETE ===")
print(result.to_string(index=False))
print("Saved:", OUT / "O4_Three_Case_Curated_Status.csv")
print("No model inference or training performed.")
