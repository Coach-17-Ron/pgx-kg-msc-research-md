import sys
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

from data_v1 import load_phase_c_seed
from ranking_v1 import (
    pu_pairwise_loss,
    sample_train_comparisons,
    evaluate_candidate_ranking,
)


# Test 1: Pairwise ranking loss should be lower
# when positives score above unlabelled pairs.
positive = torch.tensor([2.0, 3.0], requires_grad=True)
unlabelled = torch.tensor([
    [0.0, 1.0],
    [1.0, 2.0],
], requires_grad=True)

good_loss = pu_pairwise_loss(positive, unlabelled)
bad_loss = pu_pairwise_loss(
    positive - 5.0, unlabelled
)

assert good_loss < bad_loss
good_loss.backward()
assert positive.grad is not None
assert unlabelled.grad is not None
print("PASS: Ranking loss and gradients")


# Test 2: Exact synthetic ranking results.
# Drug 10: positive gene 100 ranks first.
# Drug 20: positive gene 200 ranks third.
drugs = torch.tensor([10, 20])
genes = torch.tensor([100, 200, 300, 400])

scores = torch.tensor([
    [0.9, 0.1, 0.3, 0.2],
    [0.9, 0.2, 0.5, 0.7],
])

positives = torch.tensor([
    [10, 20],
    [100, 200],
])

summary, rows = evaluate_candidate_ranking(
    drugs, genes, scores, positives
)

expected_mrr = (1.0 + 1.0 / 4.0) / 2.0

assert abs(summary["MRR"] - expected_mrr) < 1e-8
assert summary["Hits@1"] == 0.5
assert summary["Hits@5"] == 1.0
assert summary["Hits@10"] == 1.0
assert summary["Recall@10"] == 1.0

print("PASS: Synthetic ranking metrics")


# Test 3: Multiple positives per drug.
multi_positives = torch.tensor([
    [10, 10, 20],
    [100, 300, 200],
])

multi_summary, multi_rows = evaluate_candidate_ranking(
    drugs, genes, scores, multi_positives
)

assert multi_summary["positive_pairs"] == 3
assert multi_summary["evaluated_drugs"] == 2
assert multi_summary["Recall@10"] == 1.0

print("PASS: Multi-positive evaluation")


# Test 4: Verify sampler on real training data.
data = load_phase_c_seed(17)

batch = data.supervision["train_positive"][:, :32]

generator = torch.Generator().manual_seed(2026)

drug_ids, positive_genes, unlabelled_genes = (
    sample_train_comparisons(
        data,
        batch,
        n_unlabelled=16,
        generator=generator,
    )
)

assert drug_ids.shape == (32,)
assert positive_genes.shape == (32,)
assert unlabelled_genes.shape == (32, 16)

for i, drug in enumerate(drug_ids.tolist()):
    eligible = set(data.blocked_train[drug].tolist())
    sampled = set(unlabelled_genes[i].tolist())

    assert len(sampled) == 16
    assert sampled <= eligible
    assert int(positive_genes[i]) not in sampled

print("PASS: Real supervision sampling")


# Test 5: Validate full candidate-universe evaluation
# on a deterministic synthetic score matrix.
val_drugs = torch.unique(
    data.supervision["validation_positive"][0],
    sorted=True
)

generator = torch.Generator().manual_seed(123)
val_scores = torch.randn(
    len(val_drugs),
    len(data.candidate_gene_ids),
    generator=generator,
)

result, _ = evaluate_candidate_ranking(
    val_drugs,
    data.candidate_gene_ids,
    val_scores,
    data.supervision["validation_positive"],
)

assert result["evaluated_drugs"] == len(val_drugs)
assert result["positive_pairs"] == 396

for metric in (
    "MRR", "Hits@1", "Hits@5",
    "Hits@10", "Recall@10"
):
    assert 0.0 <= result[metric] <= 1.0

print("PASS: Full candidate-universe evaluation")

print("\n=== PHASE C3 TEST RESULTS ===")
for key, value in result.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nSUCCESS: Phase C3 ranking module verified.")
