"""Ranking evaluation, version 2.

Supersedes ranking_v1.py. Three changes, all additive:

1.  Metric definitions are now explicit and both are reported.

    best_rank  - one evaluation instance per DRUG, scored on that
                 drug's single best-ranked positive. This is exactly
                 what ranking_v1.py computed. Kept as the default so
                 that every previously reported number reproduces.

    per_pair   - one evaluation instance per POSITIVE PAIR. This is
                 what the research report's section 8.4 describes in
                 words ("the proportion of evaluated positive
                 instances whose relevant genes are ranked within the
                 top K"). Reported micro (over all pairs) and macro
                 (mean within drug, then across drugs).

2.  Filtered ranking is available. Under filtered ranking a positive's
    rank ignores the drug's OTHER known positives sitting above it,
    which is the convention used by most knowledge-graph link
    prediction work. Raw ranking (the v1 behaviour) remains default.

3.  Per-drug and per-pair rows are returned so that paired statistical
    tests can be run across models on the same held-out drugs. The v1
    evaluator returned only aggregates, which is why no paired test on
    test-set performance was possible.

Unknown pairs remain unlabelled comparisons, never confirmed
biological negatives. Ties break deterministically by candidate
column order, as in v1.

Backwards compatibility contract
--------------------------------
evaluate_candidate_ranking(drug_ids, candidate_gene_ids, scores,
                           positive_pairs)
with no further arguments returns a summary dict whose MRR, Hits@1,
Hits@5, Hits@10, Recall@10, evaluated_drugs, total_drugs and
positive_pairs keys are numerically identical to ranking_v1.py.
Verified by scripts/phase_c/test_ranking_v2.py.
"""

import torch


METRICS = (
    "MRR", "Hits@1", "Hits@5",
    "Hits@10", "Recall@10"
)

PER_PAIR_METRICS = (
    "pair_MRR_micro", "pair_Hits@1_micro",
    "pair_Hits@5_micro", "pair_Hits@10_micro",
    "pair_MRR_macro", "pair_Hits@1_macro",
    "pair_Hits@5_macro", "pair_Hits@10_macro",
)


def pu_pairwise_loss(positive_scores, unlabelled_scores):
    """Softplus pairwise ranking loss. Unchanged from v1.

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
    return torch.nn.functional.softplus(difference).mean()


def sample_train_comparisons(
    data, positive_pairs, n_unlabelled=16, generator=None
):
    """Return positive drug/gene IDs and sampled unlabelled genes.

    Unchanged from v1.
    """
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
    filtered=False,
    return_rows=False,
):
    """Rank the complete candidate universe for each drug.

    drug_ids: [D], chemical-local IDs
    candidate_gene_ids: [G], gene-local IDs
    scores: [D, G], higher means more relevant
    positive_pairs: [2, P]

    filtered: if True, a positive's rank discounts the drug's other
              known positives ranked above it. Default False, which
              is the raw protocol used in all v1 results.
    return_rows: if True, also return per-drug and per-pair rows for
              paired statistical testing.

    This evaluator does not access any test labels; the caller
    decides which label partition to pass in.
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
    column_to_gene = {
        i: int(gene)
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

    per_drug = []
    per_pair = []

    for i, drug in enumerate(drug_ids.tolist()):
        positives = positives_by_drug.get(drug, set())
        if not positives:
            continue

        # Stable descending sort breaks equal-score ties by the
        # original candidate-gene column ordering, as in v1.
        order = torch.argsort(
            scores[i], descending=True, stable=True
        ).tolist()

        # Raw rank of every positive, in ranked order.
        raw_ranks = {}
        seen_positives = 0
        for rank, column in enumerate(order, start=1):
            if column in positives:
                raw_ranks[column] = rank
                seen_positives += 1
                if seen_positives == len(positives):
                    break

        # Filtered rank: discount this drug's other positives above.
        ordered_columns = sorted(
            raw_ranks, key=lambda c: raw_ranks[c]
        )
        filtered_ranks = {
            column: raw_ranks[column] - position
            for position, column in enumerate(ordered_columns)
        }

        ranks_in_use = (
            filtered_ranks if filtered else raw_ranks
        )

        rank_values = list(ranks_in_use.values())
        first = min(rank_values)

        # v1-compatible, per-drug best-rank metrics.
        drug_row = {
            "drug_id": drug,
            "n_positives": len(positives),
            "best_rank": first,
            "MRR": 1.0 / first,
            "Hits@1": float(first <= 1),
            "Hits@5": float(first <= 5),
            "Hits@10": float(first <= 10),
            "Recall@10": (
                sum(rank <= 10 for rank in rank_values)
                / len(positives)
            ),
        }

        # Per-pair metrics, macro component for this drug.
        drug_row["pair_MRR_macro"] = sum(
            1.0 / rank for rank in rank_values
        ) / len(rank_values)
        for k in (1, 5, 10):
            drug_row[f"pair_Hits@{k}_macro"] = sum(
                float(rank <= k) for rank in rank_values
            ) / len(rank_values)

        per_drug.append(drug_row)

        for column, rank in ranks_in_use.items():
            per_pair.append({
                "drug_id": drug,
                "gene_id": column_to_gene[column],
                "rank": rank,
                "raw_rank": raw_ranks[column],
                "filtered_rank": filtered_ranks[column],
                "reciprocal_rank": 1.0 / rank,
                "hit@1": float(rank <= 1),
                "hit@5": float(rank <= 5),
                "hit@10": float(rank <= 10),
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

    # Per-pair micro: every positive pair weighted equally.
    summary["pair_MRR_micro"] = sum(
        row["reciprocal_rank"] for row in per_pair
    ) / len(per_pair)
    for k in (1, 5, 10):
        summary[f"pair_Hits@{k}_micro"] = sum(
            row[f"hit@{k}"] for row in per_pair
        ) / len(per_pair)

    # Per-pair macro: mean within drug, then across drugs.
    summary["pair_MRR_macro"] = sum(
        row["pair_MRR_macro"] for row in per_drug
    ) / len(per_drug)
    for k in (1, 5, 10):
        summary[f"pair_Hits@{k}_macro"] = sum(
            row[f"pair_Hits@{k}_macro"] for row in per_drug
        ) / len(per_drug)

    summary["ranking_protocol"] = (
        "filtered" if filtered else "raw"
    )
    summary["tie_breaking"] = "stable_candidate_column_order"
    summary["aggregation_primary"] = "per_drug_best_rank"
    summary["evaluated_drugs"] = len(per_drug)
    summary["total_drugs"] = len(drug_ids)
    summary["positive_pairs"] = int(positive_pairs.shape[1])
    summary["evaluated_pairs"] = len(per_pair)

    if return_rows:
        return summary, per_drug, per_pair

    return summary, per_drug
