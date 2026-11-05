from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch


SEEDS = (17, 29, 43, 71, 101)

LABEL_CATEGORIES = (
    "positive",
    "explicit_negative",
    "ambiguous",
)


@dataclass
class PhaseCData:
    seed: int
    graph: object
    supervision: dict
    molecular_x: torch.Tensor
    molecular_mask: torch.Tensor
    train_drug_ids: torch.Tensor
    validation_drug_ids: torch.Tensor
    test_drug_ids: torch.Tensor
    candidate_gene_ids: torch.Tensor
    descriptor_mean: torch.Tensor
    descriptor_std: torch.Tensor
    blocked_train: dict

    def sample_unlabelled(
        self, drug_id, n, generator=None
    ):
        """Sample candidate genes lacking training annotations.

        These are UNLABELLED pairs, not confirmed negatives.
        """
        drug_id = int(drug_id)
        if drug_id not in self.blocked_train:
            raise ValueError(
                "Sampling is restricted to drugs with "
                "training-positive associations"
            )

        eligible = self.blocked_train[drug_id]

        if len(eligible) < n:
            raise ValueError(
                f"Only {len(eligible)} eligible genes"
            )

        selection = torch.randperm(
            len(eligible), generator=generator
        )[:n]

        return eligible[selection]


def load_phase_c_seed(seed, root="."):
    if seed not in SEEDS:
        raise ValueError(f"Unsupported seed: {seed}")

    root = Path(root)

    graph_dir = (
        root / "artifacts/pyg"
        / f"v5_conservative_seed{seed}_v2"
    )
    supervision_dir = (
        root / "artifacts/pyg"
        / f"v5_conservative_seed{seed}_supervision_v1"
    )

    graph = torch.load(
        graph_dir / "heterodata.pt",
        map_location="cpu",
        weights_only=False
    )

    supervision = torch.load(
        supervision_dir / "supervision.pt",
        map_location="cpu",
        weights_only=False
    )

    node_index = pd.read_csv(
        graph_dir / "node_index.csv",
        dtype={"node_key": str, "node_type": str}
    )

    split = pd.read_csv(
        root / "data/splits/v5_cold_drug_v1"
        / f"seed_{seed}.csv",
        dtype={"node_key": str, "split": str}
    )

    chemical_rows = node_index.loc[
        node_index["node_type"] == "Chemical",
        ["node_key", "local_id"]
    ]

    chemical_ids = dict(zip(
        chemical_rows["node_key"],
        chemical_rows["local_id"].astype(int)
    ))

    partition_ids = {}

    for partition in ("train", "validation", "test"):
        keys = split.loc[
            split["split"] == partition, "node_key"
        ].tolist()

        partition_ids[partition] = torch.tensor(
            [chemical_ids[key] for key in keys],
            dtype=torch.long
        )

    chemical = graph["Chemical"]

    fp = chemical.morgan_fp.float()
    descriptors = chemical.descriptors_raw.float()
    available = chemical.molecular_feature_available.bool()

    assert fp.shape == (1341, 2048)
    assert descriptors.shape == (1341, 9)
    assert available.shape == (1341,)

    # Fit on available training drugs only.
    train_ids = partition_ids["train"]

    if not bool(available[train_ids].all()):
        raise AssertionError(
            "Some training drugs lack molecular features"
        )

    train_desc = descriptors[train_ids]

    if not bool(torch.isfinite(train_desc).all()):
        raise AssertionError(
            "Non-finite training descriptors"
        )

    mean = train_desc.mean(dim=0)
    std = train_desc.std(dim=0, unbiased=False)

    # Constant descriptor columns contribute zeros.
    safe_std = torch.where(
        std > 1e-8, std, torch.ones_like(std)
    )

    normalised = torch.zeros_like(descriptors)

    normalised[available] = (
        descriptors[available] - mean
    ) / safe_std

    molecular_x = torch.cat(
        [fp, normalised], dim=1
    )

    # Non-eligible chemicals are intentionally zeroed.
    molecular_x[~available] = 0

    if not bool(torch.isfinite(molecular_x).all()):
        raise AssertionError(
            "Non-finite molecular feature matrix"
        )

    candidate_ids = supervision[
        "candidate_gene_local_ids"
    ].long().cpu()

    candidate_set = set(candidate_ids.tolist())

    assert len(candidate_set) == 1717

    expected_keys = [
        f"{partition}_{category}"
        for partition in ("train", "validation")
        for category in LABEL_CATEGORIES
    ]

    labels = {}

    for key in expected_keys:
        pairs = supervision[key].long().cpu()
        assert pairs.ndim == 2
        assert pairs.shape[0] == 2
        labels[key] = pairs

    # Exclude all known training annotations from
    # positive-unlabelled comparison sampling.
    blocked = {}

    for category in LABEL_CATEGORIES:
        pairs = labels[f"train_{category}"]

        for drug, gene in pairs.T.tolist():
            blocked.setdefault(drug, set()).add(gene)

    train_positive_drugs = set(
        labels["train_positive"][0].tolist()
    )

    eligible_by_drug = {}

    for drug in sorted(train_positive_drugs):
        remaining = sorted(
            candidate_set - blocked.get(drug, set())
        )

        assert len(remaining) >= 16

        eligible_by_drug[drug] = torch.tensor(
            remaining, dtype=torch.long
        )

    return PhaseCData(
        seed=seed,
        graph=graph,
        supervision=labels,
        molecular_x=molecular_x,
        molecular_mask=available,
        train_drug_ids=partition_ids["train"],
        validation_drug_ids=partition_ids["validation"],
        test_drug_ids=partition_ids["test"],
        candidate_gene_ids=candidate_ids,
        descriptor_mean=mean,
        descriptor_std=safe_std,
        blocked_train=eligible_by_drug
    )
