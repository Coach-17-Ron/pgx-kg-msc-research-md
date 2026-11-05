from pathlib import Path
import re
import json
import hashlib
import numpy as np
import pandas as pd
import torch

SEEDS = [17, 29, 43, 71, 101]
ROOT = Path("artifacts/phase_c")
OUT = ROOT / "objective4_five_seed_shortlist_v1"
SOURCE = Path("scripts/phase_c/select_cross_model_cases_v1.py")

if OUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing output: {OUT}"
    )

assert torch.cuda.is_available(), "GPU allocation required"
assert SOURCE.exists()

OUT.mkdir(parents=True)

# Full ClinPGx universe, not just supervised positives.
labels = pd.read_csv(
    "data/processed/clinpgx_v1/drug_gene_labels.csv",
    dtype=str,
    keep_default_na=False,
)

assert len(labels) == 6733
assert not labels.duplicated(["drug_id", "gene_id"]).any()

curated = set(
    zip(
        "Chemical:" + labels.drug_id,
        "Gene:" + labels.gene_id,
    )
)

assert len(curated) == 6733

# We reuse the previously verified model-loading code.
source_text = SOURCE.read_text()

marker = "names = list(paths)"
assert source_text.count(marker) == 1
prefix = source_text.split(marker, 1)[0]

assert "SEED = 17" in prefix
assert "seed_17" in prefix
assert "scores_by_model[name] = scores.numpy()" in prefix

all_candidates = []
seed_reports = []

for seed in SEEDS:
    print(f"\n{'=' * 70}", flush=True)
    print(f"SEED {seed}", flush=True)
    print(f"{'=' * 70}", flush=True)

    # Reconstruct the original five models using their
    # exact saved architecture and preprocessing.
    code = prefix.replace(
        "SEED = 17", f"SEED = {seed}"
    ).replace(
        "seed_17", f"seed_{seed}"
    )

    environment = {
        "__name__": f"objective4_inference_seed_{seed}",
        "__file__": str(SOURCE),
    }

    exec(
        compile(code, str(SOURCE), "exec"),
        environment,
    )

    data = environment["data"]
    drugs = environment["drugs"].cpu().numpy()
    candidates = environment["candidate"].cpu().numpy()
    x = environment["x"]
    scores_by_model = dict(environment["scores_by_model"])

    assert set(scores_by_model) == {
        "GCN", "GraphSAGE", "RGCN", "RGAT", "HGT"
    }

    # Molecular-only MLP, matching the original
    # training script's architecture.
    from torch import nn

    class MolecularRanker(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(2057, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
            )
            self.gene_embeddings = nn.Embedding(1717, 128)
            self.gene_bias = nn.Parameter(torch.zeros(1717))

        def forward(self, drug_x):
            z = self.encoder(drug_x)
            return (
                z @ self.gene_embeddings.weight.T
                + self.gene_bias
            )

    mlp_path = (
        ROOT / "molecular_matched_v1"
        / f"seed_{seed}/best_checkpoint.pt"
    )

    checkpoint = torch.load(
        mlp_path,
        map_location="cpu",
        weights_only=False,
    )

    if "seed" in checkpoint:
        assert int(checkpoint["seed"]) == seed

    mlp = MolecularRanker().to("cuda")
    mlp.load_state_dict(checkpoint["model_state_dict"])
    mlp.eval()

    with torch.no_grad():
        scores_by_model["MLP"] = (
            mlp(x[torch.as_tensor(
                drugs, device="cuda", dtype=torch.long
            )])
            .detach().cpu().numpy()
        )

    del mlp
    torch.cuda.empty_cache()

    # Independently verify MLP reconstruction.
    from ranking_v1 import evaluate_candidate_ranking

    reconstructed, _ = evaluate_candidate_ranking(
        torch.as_tensor(drugs),
        torch.as_tensor(candidates),
        torch.as_tensor(scores_by_model["MLP"]),
        data.supervision["validation_positive"],
    )

    stored_mrr = checkpoint["validation_metrics"]["MRR"]
    assert abs(reconstructed["MRR"] - stored_mrr) < 1e-5, (
        seed, reconstructed["MRR"], stored_mrr
    )

    print(
        f"MLP reconstructed validation MRR: "
        f"{reconstructed['MRR']:.4f} PASS",
        flush=True,
    )

    # Canonical local ID -> ClinPGx node mapping.
    index_path = Path(
        f"artifacts/pyg/"
        f"v5_conservative_seed{seed}_v2/node_index.csv"
    )

    node_index = pd.read_csv(
        index_path,
        dtype={
            "node_key": str,
            "node_type": str,
            "local_id": int,
        },
    )

    lookup = {
        (r.node_type, int(r.local_id)): r.node_key
        for r in node_index.itertuples(index=False)
    }

    drug_nodes = [
        lookup[("Chemical", int(i))]
        for i in drugs
    ]

    gene_nodes = [
        lookup[("Gene", int(i))]
        for i in candidates
    ]

    # Verify drug eligibility against original splits.
    split = pd.read_csv(
        f"data/splits/v5_cold_drug_v1/seed_{seed}.csv",
        dtype=str,
    ).set_index("node_key")

    assert all(
        split.loc[d, "split"] == "validation"
        for d in drug_nodes
    )

    models = [
        "MLP", "GCN", "GraphSAGE",
        "RGCN", "RGAT", "HGT",
    ]

    shape = (len(drug_nodes), len(gene_nodes))

    for model in models:
        matrix = scores_by_model[model]
        assert matrix.shape == shape
        assert np.isfinite(matrix).all()

    seed_rows = []

    for i, drug_node in enumerate(drug_nodes):
        eligible_columns = [
            j for j, gene_node in enumerate(gene_nodes)
            if (drug_node, gene_node) not in curated
        ]

        assert eligible_columns, drug_node

        # Within-drug, unannotated-pair ranks.
        ranks = {}
        for model in models:
            values = scores_by_model[model][
                i, eligible_columns
            ]
            order = np.argsort(
                -values, kind="stable"
            )
            r = np.empty(len(order), dtype=int)
            r[order] = np.arange(1, len(order) + 1)
            ranks[model] = r

        # Reciprocal rank fusion across six models.
        rrf = sum(
            1.0 / (60.0 + ranks[m])
            for m in models
        ) / len(models)

        votes10 = sum(
            (ranks[m] <= 10).astype(int)
            for m in models
        )

        votes20 = sum(
            (ranks[m] <= 20).astype(int)
            for m in models
        )

        # Deterministic ranking and tie resolution.
        ordering = sorted(
            range(len(eligible_columns)),
            key=lambda j: (
                -float(rrf[j]),
                -int(votes10[j]),
                gene_nodes[eligible_columns[j]],
            )
        )

        # Retain top 20 per drug for auditability.
        for position, j in enumerate(ordering[:20], 1):
            gene_node = gene_nodes[eligible_columns[j]]

            record = {
                "seed": seed,
                "drug_node": drug_node,
                "gene_node": gene_node,
                "consensus_position": position,
                "rrf_score": float(rrf[j]),
                "model_votes_top10": int(votes10[j]),
                "model_votes_top20": int(votes20[j]),
                "eligible_gene_count": len(eligible_columns),
            }

            for model in models:
                record[f"rank_{model}"] = int(
                    ranks[model][j]
                )

            seed_rows.append(record)

    seed_df = pd.DataFrame(seed_rows)

    assert not seed_df.duplicated(
        ["seed", "drug_node", "gene_node"]
    ).any()

    assert all(
        (d, g) not in curated
        for d, g in zip(
            seed_df.drug_node,
            seed_df.gene_node,
        )
    )

    seed_df.to_csv(
        OUT / f"seed_{seed}_top20_per_drug.csv",
        index=False,
    )

    all_candidates.append(seed_df)

    seed_reports.append({
        "seed": seed,
        "validation_drugs_scored": len(drug_nodes),
        "candidate_genes": len(gene_nodes),
        "eligible_top20_records": len(seed_df),
        "models": models,
    })

    print(
        f"Saved {len(seed_df)} unannotated "
        f"candidate ranking records",
        flush=True,
    )

    # Release seed-specific GPU objects.
    environment.clear()
    del scores_by_model, data, x
    torch.cuda.empty_cache()

combined = pd.concat(all_candidates, ignore_index=True)
combined.to_csv(
    OUT / "O4_All_Seed_Top20_Candidates.csv",
    index=False,
)

# Freeze a balanced exploratory shortlist:
# six candidates per seed, no duplicate drug.
# At most one gene per drug, favouring consensus.
shortlist = []
used_drugs = set()
used_pairs = set()

for seed in SEEDS:
    subset = combined.loc[
        combined.seed.eq(seed)
    ].sort_values(
        [
            "model_votes_top10",
            "rrf_score",
            "drug_node",
            "gene_node",
        ],
        ascending=[False, False, True, True],
        kind="stable",
    )

    chosen = 0

    for row in subset.itertuples(index=False):
        pair = (row.drug_node, row.gene_node)

        if row.drug_node in used_drugs:
            continue
        if pair in used_pairs:
            continue

        shortlist.append(row._asdict())
        used_drugs.add(row.drug_node)
        used_pairs.add(pair)
        chosen += 1

        if chosen == 6:
            break

    if chosen != 6:
        raise RuntimeError(
            f"Seed {seed}: only {chosen} distinct drugs "
            f"available for the six allocated selections"
        )

final = pd.DataFrame(shortlist)

assert len(final) == 30
assert final.drug_node.nunique() == 30

# Add the number of validation splits in which
# each selected drug was eligible.
split_tables = {}
for seed in SEEDS:
    split_tables[seed] = pd.read_csv(
        f"data/splits/v5_cold_drug_v1/seed_{seed}.csv",
        dtype=str,
    ).set_index("node_key")["split"].to_dict()

final["validation_eligible_seeds"] = final.drug_node.map(
    lambda drug: ",".join(
        str(seed) for seed in SEEDS
        if split_tables[seed].get(drug) == "validation"
    )
)

# Record selection order.
final.insert(
    0, "candidate_number",
    np.arange(1, 31),
)

shortlist_path = OUT / "O4_Frozen_30_Candidate_Shortlist.csv"
final.to_csv(shortlist_path, index=False)

manifest = {
    "version": "objective4_five_seed_shortlist_v1",
    "selection_status": "FROZEN_EXPLORATORY",
    "seeds": SEEDS,
    "models": [
        "MLP", "GCN", "GraphSAGE",
        "RGCN", "RGAT", "HGT",
    ],
    "curated_pairs_excluded": len(curated),
    "curated_states_excluded": [
        "associated",
        "ambiguous",
        "not associated",
    ],
    "source_of_drug_eligibility":
        "data/splits/v5_cold_drug_v1/seed_*.csv",
    "candidate_rank_rule":
        "Six-model reciprocal rank fusion, k=60",
    "selection_rule":
        "Six cases per seed, distinct drugs, "
        "top-10 agreement then RRF",
    "limitation":
        "Exploratory validation-based prioritisation; "
        "not external biological validation",
    "literature_used_for_selection": False,
    "per_seed_reports": seed_reports,
    "sha256": hashlib.sha256(
        shortlist_path.read_bytes()
    ).hexdigest(),
}

(OUT / "shortlist_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print("\n=== FINAL SHORTLIST ===")
print(
    final[
        [
            "candidate_number",
            "seed",
            "drug_node",
            "gene_node",
            "model_votes_top10",
            "rrf_score",
            "validation_eligible_seeds",
        ]
    ].to_string(index=False)
)

print("\nSaved:", shortlist_path)
print("SHA256:", manifest["sha256"])
print("SUCCESS: Five-seed shortlist frozen")
print("No test-set rankings or PubMed evidence used")
