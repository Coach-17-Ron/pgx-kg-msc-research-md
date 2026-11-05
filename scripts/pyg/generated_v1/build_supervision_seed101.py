from pathlib import Path
import json
import pandas as pd
import torch

SEED = 101

PYG = Path("artifacts/pyg/v5_conservative_seed101_v2")
SUP = Path("data/splits/v5_supervision_v1")
OUT = Path("artifacts/pyg/v5_conservative_seed101_supervision_v1")

if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite {OUT}")

index = pd.read_csv(
    PYG / "node_index.csv",
    dtype={"node_key": str, "node_type": str, "local_id": int}
)

assert not index.node_key.duplicated().any()

drugs = index[index.node_type == "Chemical"]
genes = index[index.node_type == "Gene"]

drug_map = dict(zip(drugs.node_key, drugs.local_id))
gene_map = dict(zip(genes.node_key, genes.local_id))

candidates = pd.read_csv(
    SUP / "candidate_genes.csv", dtype=str
).gene_node.tolist()

candidate_ids = [gene_map[g] for g in candidates]

assert len(candidate_ids) == 1717
assert len(set(candidate_ids)) == 1717

payload = {
    "candidate_gene_local_ids": torch.tensor(
        candidate_ids, dtype=torch.long
    )
}

counts = {}

for partition in ["train", "validation"]:
    for label in [
        "positive", "explicit_negative", "ambiguous"
    ]:
        path = (
            SUP / f"seed_{SEED}" /
            f"{partition}_{label}.csv"
        )

        frame = pd.read_csv(path, dtype=str)

        d = torch.tensor(
            [drug_map[k] for k in frame.drug_node],
            dtype=torch.long
        )
        g = torch.tensor(
            [gene_map[k] for k in frame.gene_node],
            dtype=torch.long
        )

        pairs = torch.stack([d, g], dim=0)

        key = f"{partition}_{label}"
        payload[key] = pairs
        counts[key] = len(frame)

        assert pairs.shape == (2, len(frame))

OUT.mkdir(parents=True)

torch.save(
    payload,
    OUT / "supervision.pt"
)

manifest = {
    "seed": SEED,
    "graph": str(PYG),
    "candidate_genes": len(candidate_ids),
    "counts": counts,
    "note": (
        "Training and validation supervision only. "
        "Test labels deliberately excluded. "
        "Drug and gene indices are type-local PyG indices."
    )
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== SEED 17 PYG SUPERVISION ===")
print("Candidate genes:", len(candidate_ids))

for key, value in counts.items():
    print(f"{key}: {value}")

print("\nTest labels included: NO")
print("Saved:", OUT)
print("SUCCESS: Supervision alignment complete.")
