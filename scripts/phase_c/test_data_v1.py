import sys
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent)
)

from data_v1 import load_phase_c_seed, SEEDS


for seed in SEEDS:
    data = load_phase_c_seed(seed)

    assert data.molecular_x.shape == (1341, 2057)
    assert data.candidate_gene_ids.shape == (1717,)

    assert len(data.train_drug_ids) in range(750, 765)
    assert len(data.validation_drug_ids) in range(90, 105)
    assert len(data.test_drug_ids) in range(90, 105)

    # Training descriptors must be approximately
    # zero-centred after normalisation.
    train_desc = data.molecular_x[
        data.train_drug_ids, 2048:
    ]

    assert torch.allclose(
        train_desc.mean(dim=0),
        torch.zeros(9),
        atol=1e-5
    )

    # Missing molecular features must remain zero.
    assert torch.all(
        data.molecular_x[~data.molecular_mask] == 0
    )

    # Sampling must be deterministic when using
    # an explicitly seeded generator.
    drug = int(
        data.supervision["train_positive"][0, 0]
    )

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)

    sample1 = data.sample_unlabelled(
        drug, 16, generator=g1
    )
    sample2 = data.sample_unlabelled(
        drug, 16, generator=g2
    )

    assert torch.equal(sample1, sample2)
    assert len(set(sample1.tolist())) == 16

    # Exclude every annotated training category.
    for category in (
        "positive", "explicit_negative", "ambiguous"
    ):
        pairs = data.supervision[
            f"train_{category}"
        ]

        annotated = {
            int(gene)
            for d, gene in pairs.T.tolist()
            if int(d) == drug
        }

        assert not (
            set(sample1.tolist()) & annotated
        )

    print(
        f"Seed {seed}: PASS | "
        f"molecular={tuple(data.molecular_x.shape)} | "
        f"train={len(data.train_drug_ids)} | "
        f"validation={len(data.validation_drug_ids)} | "
        f"candidate_genes={len(data.candidate_gene_ids)}"
    )

print("\nSUCCESS: Phase C2 shared data loader verified.")
