"""Common positive-unlabelled ranking and evaluation.

Unknown pairs are sampled as unlabelled comparisons,
not treated as confirmed biological negatives.

All evaluation metrics are macro-averaged per drug.
"""

import torch
import torch.nn.functional as F


METRICS = (
    "MRR", "Hits@1", "Hits@5",
    "Hits@10", "Recall@10"
)


def pu_pairwise_loss(positive_scores, unlabelled_scores):
    """Softplus pairwise ranking loss.

    positive_scores: [B]
    unlabelled_scores: [B, K]
    """
    if positive_scores.ndim != 1:
        raise ValueError("Positive scores must be [B]")
    if unlabelled_scores.ndim != 2:
        raise ValueError("Unlabelled scores must be [B, K]")
    if unlabelled_scores.shape[0] != positive_scores.shape[0]:
        raise ValueError("Batch sizes differ")
    if positive_scores.numel() == 0 or unlabelled_scores.shape[1] == 0:
        raise ValueError("Empty training comparison")
    if not torch.isfinite(positive_scores).all():
        raise ValueError("Non-finite positive scores")
    if not torch.isfinite(unlabelled_scores).all():
        raise ValueError("Non-finite unlabelled scores")

    difference = (
        unlabelled_scores - positive_scores[:, None]
    )
    return F.softplus(difference).mean()


def sample_train_comparisons(
    data, positive_pairs, n_unlabelled=16, generator=None
):
    """Return positive drug/gene IDs and sampled unlabelled genes."""
    if positive_pairs.ndim != 2 or positive_pairs.shape[0] != 2:
        raise ValueError("Expected pair indices [2, B]")

    drugs = positive_pairs[0].long().cpu()
    positive_genes = positive_pairs[1].long().cpu()

    if drugs.numel() == 0:
        raise ValueError("Empty positive batch")

    unlabelled = torch.stack([
        data.sample_unlabelled(
            int(drug), n_unlabelled, generator=generator
        )
        for drug in drugs.tolist()
    ])

    return drugs, positive_genes, unlabelled


def evaluate_candidate_ranking(
    drug_ids,
    candidate_gene_ids,
    scores,
    positive_pairs,
):
    """Rank the complete candidate universe for each drug.

    drug_ids: [D], chemical-local IDs
    candidate_gene_ids: [G], gene-local IDs
    scores: [D, G], higher means more relevant
    positive_pairs: [2, P], validation positive pairs

    Ties are broken deterministically by candidate order.
    This evaluator does not access any test labels.
    """
    drug_ids = torch.as_tensor(drug_ids).long().cpu()
    candidate_gene_ids = (
        torch.as_tensor(candidate_gene_ids).long().cpu()
    )
    scores = torch.as_tensor(scores).detach().cpu()
    positive_pairs = (
        torch.as_tensor(positive_pairs).long().cpu()
    )

    if drug_ids.ndim != 1 or candidate_gene_ids.ndim != 1:
        raise ValueError("Drug/candidate IDs must be vectors")
    if scores.shape != (
        len(drug_ids), len(candidate_gene_ids)
    ):
        raise ValueError(
            "Scores must have shape [drugs, candidate genes]"
        )
    if positive_pairs.ndim != 2 or positive_pairs.shape[0] != 2:
        raise ValueError("Positive pairs must have shape [2, P]")
    if not torch.isfinite(scores).all():
        raise ValueError("Scores contain non-finite values")
    if len(set(drug_ids.tolist())) != len(drug_ids):
        raise ValueError("Duplicate evaluation drugs")
    if len(set(candidate_gene_ids.tolist())) != len(candidate_gene_ids):
        raise ValueError("Duplicate candidate genes")
    if len(drug_ids) == 0 or len(candidate_gene_ids) == 0:
        raise ValueError("Empty evaluation universe")

    gene_to_column = {
        int(gene): i
        for i, gene in enumerate(candidate_gene_ids.tolist())
    }

    positives_by_drug = {}
    valid_drugs = set(drug_ids.tolist())

    for drug, gene in positive_pairs.T.tolist():
        if drug not in valid_drugs:
            raise ValueError(
                f"Positive label for non-evaluation drug: {drug}"
            )
        if gene not in gene_to_column:
            raise ValueError(
                f"Positive gene not in candidate universe: {gene}"
            )
        positives_by_drug.setdefault(drug, set()).add(
            gene_to_column[gene]
        )

    # The evaluation set may contain drugs without positives.
    # Exclude those from positive-ranking metrics explicitly.
    per_drug = []

    for i, drug in enumerate(drug_ids.tolist()):
        positives = positives_by_drug.get(drug, set())
        if not positives:
            continue

        # Stable descending sort breaks equal-score ties
        # by the original candidate-gene column ordering.
        order = torch.argsort(
            scores[i], descending=True, stable=True
        ).tolist()

        ranks = [
            rank
            for rank, column in enumerate(order, start=1)
            if column in positives
        ]
        first = min(ranks)

        per_drug.append({
            "drug_id": drug,
            "n_positives": len(positives),
            "MRR": 1.0 / first,
            "Hits@1": float(first <= 1),
            "Hits@5": float(first <= 5),
            "Hits@10": float(first <= 10),
            "Recall@10": (
                sum(rank <= 10 for rank in ranks)
                / len(positives)
            ),
        })

    if not per_drug:
        raise ValueError(
            "No evaluation drugs have positive labels"
        )

    summary = {
        metric: sum(row[metric] for row in per_drug)
        / len(per_drug)
        for metric in METRICS
    }
    summary["evaluated_drugs"] = len(per_drug)
    summary["total_drugs"] = len(drug_ids)
    summary["positive_pairs"] = int(positive_pairs.shape[1])

    return summary, per_drug
