import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_v1 import load_phase_c_seed
from hetero_encoder_v1 import NODE_TYPES
from train_rgcn_v1 import RGCNRanker
from ranking_v1 import evaluate_candidate_ranking

SEED = 17
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

data = load_phase_c_seed(SEED)
root = Path("artifacts/phase_c/heterogeneous_view_v1")

graph = torch.load(
    root / f"seed_{SEED}.pt",
    map_location="cpu",
    weights_only=False
)

manifest = json.loads((root / "manifest.json").read_text())
relations = [
    tuple(r) for r in manifest["relation_vocabulary"]
]

counts = {
    node_type: graph[node_type].num_nodes
    for node_type in NODE_TYPES
}

offsets = {}
cursor = 0

for node_type in NODE_TYPES:
    offsets[node_type] = cursor
    cursor += counts[node_type]

edges = []
types = []

for relation_id, relation in enumerate(relations):
    source, _, target = relation
    ei = graph[relation].edge_index.clone()
    ei[0] += offsets[source]
    ei[1] += offsets[target]

    edges.append(ei)
    types.append(torch.full(
        (ei.shape[1],), relation_id,
        dtype=torch.long
    ))

edge_index = torch.cat(edges, dim=1).to(device)
edge_type = torch.cat(types).to(device)

x = data.molecular_x.clone()
x[:, 2048:] = x[:, 2048:].clamp(-10, 10)
x = x.to(device)

available = data.molecular_mask.to(device)
candidates = data.candidate_gene_ids.to(device)

ckpt_path = Path(
    "artifacts/phase_c/rgcn_v1/"
    "seed_17/heterogeneous/full30/best_checkpoint.pt"
)

ckpt = torch.load(
    ckpt_path,
    map_location="cpu",
    weights_only=False
)

model = RGCNRanker(
    counts, len(relations), len(candidates)
).to(device)

model.load_state_dict(ckpt["model_state_dict"])
model.eval()

validation_pairs = data.supervision["validation_positive"]
validation_drugs = torch.unique(
    validation_pairs[0], sorted=True
)

# Group by evidence provenance.
def source_group(relation):
    name = relation[1]

    if "STRING" in name:
        return "STRING"
    if "Reactome" in name:
        return "Reactome"
    if "ClinPGx" in name:
        return "ClinPGx"
    if "SSI_DDI" in name:
        return "SSI_DDI"

    raise ValueError(f"Unclassified relation: {relation}")

groups = {
    i: source_group(relation)
    for i, relation in enumerate(relations)
}

conditions = [
    "full",
    "remove_STRING",
    "remove_Reactome",
    "remove_ClinPGx",
    "remove_SSI_DDI",
    "no_edges"
]

results = {}

print("=== RGCN SOURCE-REMOVAL DIAGNOSTIC ===")
print("Checkpoint:", ckpt_path)
print("Validation drugs:", len(validation_drugs))

for condition in conditions:
    if condition == "full":
        keep = torch.ones(
            edge_type.numel(),
            dtype=torch.bool,
            device=device
        )
    elif condition == "no_edges":
        keep = torch.zeros(
            edge_type.numel(),
            dtype=torch.bool,
            device=device
        )
    else:
        removed_group = condition.removeprefix("remove_")
        keep = torch.ones(
            edge_type.numel(),
            dtype=torch.bool,
            device=device
        )

        for relation_id, group in groups.items():
            if group == removed_group:
                keep &= (edge_type != relation_id)

    reduced_ei = edge_index[:, keep]
    reduced_et = edge_type[keep]

    with torch.no_grad():
        scores = model(
            validation_drugs.to(device),
            x, available,
            reduced_ei, reduced_et,
            candidates, offsets
        )

    metrics, _ = evaluate_candidate_ranking(
        validation_drugs,
        data.candidate_gene_ids,
        scores,
        validation_pairs
    )

    results[condition] = {
        "edges": int(reduced_et.numel()),
        "metrics": {
            k: float(v)
            for k, v in metrics.items()
        }
    }

    print(
        f"{condition:17s} "
        f"edges={reduced_et.numel():6d} "
        f"MRR={metrics['MRR']:.4f} "
        f"H10={metrics['Hits@10']:.4f} "
        f"R10={metrics['Recall@10']:.4f}"
    )

print("\n=== CHANGE RELATIVE TO FULL GRAPH ===")

baseline = results["full"]["metrics"]

for condition in conditions[1:]:
    metrics = results[condition]["metrics"]
    print(
        f"{condition:17s} "
        f"dMRR={metrics['MRR'] - baseline['MRR']:+.4f} "
        f"dH10={metrics['Hits@10'] - baseline['Hits@10']:+.4f} "
        f"dR10={metrics['Recall@10'] - baseline['Recall@10']:+.4f}"
    )

out = Path(
    "artifacts/phase_c/"
    "rgcn_source_diagnostic_seed17_v1.json"
)
out.write_text(json.dumps(results, indent=2) + "\n")

print("\nSaved:", out)
print("No test labels accessed.")
print("SUCCESS: Source diagnostic completed.")
