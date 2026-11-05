from pathlib import Path
import pandas as pd
import json
import re
from collections import defaultdict

ROOT = Path(".")
SPLITS = ROOT / "data/splits/v5_supervision_v1"
OUT = ROOT / "artifacts/phase_c/objective4_multiseed_discovery_v1"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [17, 29, 43, 71, 101]

# -------------------------------------------------
# 1. Verify the five supervision partitions
# -------------------------------------------------

partitions = []
eligible_drugs = {}

for seed in SEEDS:
    frames = []

    for split in ("train", "validation", "test"):
        path = SPLITS / f"seed_{seed}" / f"{split}_positive.csv"
        assert path.is_file(), path

        df = pd.read_csv(path, dtype=str)
        assert {
            "drug_node", "gene_node", "association"
        } <= set(df.columns)

        assert df["association"].eq("associated").all()

        df["seed"] = seed
        df["split"] = split
        frames.append(df)
        partitions.append(df)

    combined = pd.concat(frames, ignore_index=True)
    assert len(combined) == 4268
    assert not combined.duplicated(
        ["drug_node", "gene_node"]
    ).any()

    train_drugs = set(frames[0]["drug_node"])
    val_drugs = set(frames[1]["drug_node"])
    test_drugs = set(frames[2]["drug_node"])

    assert not (train_drugs & val_drugs)
    assert not (train_drugs & test_drugs)
    assert not (val_drugs & test_drugs)

    eligible_drugs[seed] = val_drugs

    print(
        f"Seed {seed}: "
        f"training={len(frames[0])}, "
        f"validation={len(frames[1])}, "
        f"test={len(frames[2])}; "
        f"validation drugs={len(val_drugs)}"
    )

all_pos = pd.concat(partitions, ignore_index=True)

universe = all_pos[
    ["drug_node", "gene_node"]
].drop_duplicates()

assert len(universe) == 4268

universe.to_csv(
    OUT / "associated_positive_universe.csv",
    index=False
)

print("\nVerified associated-positive universe:", len(universe))

# -------------------------------------------------
# 2. Identify existing prediction/ranking records
# -------------------------------------------------

search_roots = [
    ROOT / "artifacts/phase_c",
    ROOT / "artifacts/pyg",
    ROOT / "data/processed",
]

keywords = (
    "rank", "prediction", "candidate",
    "shortlist", "novel", "score", "consensus"
)

ranking_candidates = []

for directory in search_roots:
    if not directory.exists():
        continue

    for path in directory.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in (".csv", ".parquet"):
            continue

        if not any(k in path.name.lower() for k in keywords):
            continue

        if OUT in path.parents:
            continue

        # Metadata inspection only: avoid reading huge
        # candidate matrices into memory.
        try:
            if path.suffix.lower() == ".csv":
                sample = pd.read_csv(path, nrows=10)
            else:
                import pyarrow.parquet as pq
                schema = pq.ParquetFile(path).schema_arrow
                sample = pd.DataFrame(columns=schema.names)

            columns = list(sample.columns)
            lower = [c.lower() for c in columns]

            has_drug = any(
                c in lower for c in (
                    "drug_node", "drug_id",
                    "chemical_node", "chemical_id"
                )
            )

            has_gene = any(
                c in lower for c in (
                    "gene_node", "gene_id"
                )
            )

            has_rank = any(
                ("rank" in c or "score" in c)
                for c in lower
            )

            ranking_candidates.append({
                "Path": str(path),
                "Columns": json.dumps(columns),
                "Has drug ID": has_drug,
                "Has gene ID": has_gene,
                "Has rank or score": has_rank,
                "File size MB": round(
                    path.stat().st_size / 1e6, 2
                ),
            })

        except Exception as exc:
            ranking_candidates.append({
                "Path": str(path),
                "Columns": f"READ ERROR: {str(exc)[:200]}",
                "Has drug ID": False,
                "Has gene ID": False,
                "Has rank or score": False,
                "File size MB": round(
                    path.stat().st_size / 1e6, 2
                ),
            })

ranking_df = pd.DataFrame(ranking_candidates)

if ranking_df.empty:
    ranking_df = pd.DataFrame(columns=[
        "Path", "Columns", "Has drug ID",
        "Has gene ID", "Has rank or score",
        "File size MB"
    ])

ranking_df.to_csv(
    OUT / "ranking_file_inventory.csv",
    index=False
)

usable = ranking_df[
    ranking_df["Has drug ID"]
    & ranking_df["Has gene ID"]
    & ranking_df["Has rank or score"]
]

print("\n=== POTENTIAL RANKING SOURCES ===")
print(
    usable[
        ["Path", "Columns"]
    ].to_string(index=False, max_colwidth=160)
)

# -------------------------------------------------
# 3. Inspect the original supervision builder
# -------------------------------------------------

builder = ROOT / "scripts/splits/build_v5_supervision.py"

print("\n=== ORIGINAL SUPERVISION BUILDER ===")

if builder.exists():
    lines = builder.read_text(errors="replace").splitlines()

    for i, line in enumerate(lines, 1):
        if any(term in line.lower() for term in (
            "read_csv", "read_parquet",
            "source", "curated", "association",
            "edges.csv", "pairs.csv"
        )):
            print(f"{i:04d}: {line}")

# -------------------------------------------------
# 4. Create a data-readiness assessment
# -------------------------------------------------

readiness = {
    "Five seeds audited": True,
    "Drug-disjoint positive partitions verified": True,
    "Associated positive universe size": len(universe),
    "Potential ranking files": int(len(usable)),
    "Complete curated association universe verified": False,
    "Novel candidate shortlist generated": False,
    "PubMed screening conducted": False,
    "Reason shortlist not yet generated": (
        "Need a verified ranking source and the complete "
        "curated universe including ambiguous and "
        "non-associated records. Associated positives "
        "alone are insufficient for a novelty exclusion."
    ),
    "Candidate selection policy": (
        "Use eligible validation drugs and saved "
        "validation/discovery rankings. Exclude every "
        "curated pair before selection. Freeze shortlist "
        "before literature screening."
    )
}

(OUT / "readiness.json").write_text(
    json.dumps(readiness, indent=2)
)

print("\n=== OBJECTIVE 4 MULTISEED READINESS ===")
for key, value in readiness.items():
    print(f"{key}: {value}")

print("\nOUTPUT DIRECTORY:", OUT)
print("No model checkpoints modified.")
print("No test rankings used for candidate selection.")
