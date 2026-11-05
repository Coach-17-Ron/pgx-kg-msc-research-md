from pathlib import Path
import json
import pandas as pd

ROOT = Path("artifacts/phase_c")

KEYWORDS = {
    "GRAPH / NO-GRAPH": [
        "graph_effect", "no_edges", "no_neighbour",
        "no_neighbor", "no_graph", "edge_ablation",
        "graph_ablation", "gnn_ablation",
        "without_edges", "zero_edges",
    ],
    "ASSOCIATED-ONLY CLINPGX": [
        "associated_only", "associated-only",
        "association_filter", "evidence_filter",
        "clinpgx_filter", "high_confidence",
        "positive_only",
    ],
    "MOLECULAR RELIANCE": [
        "molecular_reliance", "feature_mask",
        "fingerprint_mask", "descriptor_mask",
        "no_fingerprint", "no_descriptor",
    ],
}

print("\n=== EXPERIMENT PATH INVENTORY ===")

for heading, keywords in KEYWORDS.items():
    print(f"\n--- {heading} ---")
    matches = [
        p for p in ROOT.rglob("*")
        if any(k in str(p).lower() for k in keywords)
    ]

    for p in sorted(matches)[:50]:
        print(
            "[DIR] " if p.is_dir() else "[FILE]",
            p
        )

    print("Total matching paths:", len(matches))

print("\n=== TOP-LEVEL EXPERIMENT DIRECTORIES ===")

for p in sorted(ROOT.iterdir()):
    if p.is_dir():
        checkpoints = sum(
            1 for _ in p.rglob("best_checkpoint.pt")
        )
        csvs = sum(1 for _ in p.rglob("*.csv"))

        print(
            f"{p.name:45s} "
            f"checkpoints={checkpoints:<4d} "
            f"csvs={csvs}"
        )

print("\n=== RELEVANT TABLE INVENTORY ===")

for p in ROOT.rglob("*.csv"):
    name = p.name.lower()
    if any(term in name for term in [
        "ablation", "effect", "comparison",
        "associated", "graph", "source",
    ]):
        try:
            df = pd.read_csv(p, nrows=2)
            print("\nFILE:", p)
            print("COLUMNS:", list(df.columns))
        except Exception as exc:
            print("UNREADABLE:", p, str(exc))

print("\n=== MOLECULAR RELIANCE JSON STRUCTURE ===")

p = ROOT / "molecular_reliance_seed17_v1.json"

if p.exists():
    obj = json.loads(p.read_text())
    if isinstance(obj, dict):
        print("Top-level keys:", list(obj.keys()))
        for key, val in obj.items():
            if isinstance(val, dict):
                print(key, "nested keys:", list(val.keys())[:25])
            elif isinstance(val, list):
                print(key, "list entries:", len(val))
            else:
                print(key, "value:", str(val)[:150])

print("\n=== PHENOTYPE EVIDENCE JSON STRUCTURE ===")

p = ROOT / "phenotype_evidence_v1.json"

if p.exists():
    obj = json.loads(p.read_text())
    if isinstance(obj, dict):
        print("Top-level keys:", list(obj.keys()))
        for key, val in obj.items():
            if isinstance(val, dict):
                print(key, "nested keys:", list(val.keys())[:25])
            elif isinstance(val, list):
                print(key, "list entries:", len(val))

print("\nAUDIT COMPLETE")
