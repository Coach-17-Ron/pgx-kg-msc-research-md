import torch
import torch.nn as nn

NODE_TYPES = (
    "Chemical",
    "Disease",
    "Gene",
    "Haplotype",
    "Pathway",
    "Variant",
)


class HeterogeneousNodeEncoder(nn.Module):
    """Common inputs for RGCN, RGAT and HGT.

    Eligible chemicals: molecular features only.
    Other chemicals: learned identity fallback.
    Other node types: learned identity embeddings.
    """

    def __init__(self, node_counts, dim=128):
        super().__init__()

        self.dim = dim

        self.chemical_encoder = nn.Sequential(
            nn.Linear(2057, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, dim),
        )

        self.chemical_fallback = nn.Embedding(
            node_counts["Chemical"], dim
        )

        self.node_embeddings = nn.ModuleDict({
            node_type: nn.Embedding(
                node_counts[node_type], dim
            )
            for node_type in NODE_TYPES
            if node_type != "Chemical"
        })

        nn.init.normal_(
            self.chemical_fallback.weight,
            std=0.02
        )

        for embedding in self.node_embeddings.values():
            nn.init.normal_(
                embedding.weight, std=0.02
            )

    def forward(self, molecular_x, available):
        if molecular_x.ndim != 2:
            raise ValueError("Molecular input must be 2D")

        if molecular_x.shape[1] != 2057:
            raise ValueError("Expected 2057 molecular features")

        if available.dtype != torch.bool:
            raise ValueError("Availability mask must be boolean")

        if available.shape != (molecular_x.shape[0],):
            raise ValueError("Chemical mask shape mismatch")

        # Encoded molecular information for every chemical.
        molecular_z = self.chemical_encoder(molecular_x)

        # Identity embeddings only for chemicals without
        # available molecular features.
        chemical_ids = torch.arange(
            molecular_x.shape[0],
            device=molecular_x.device
        )

        fallback_z = self.chemical_fallback(
            chemical_ids
        )

        chemical_z = torch.where(
            available[:, None],
            molecular_z,
            fallback_z
        )

        representations = {"Chemical": chemical_z}

        for node_type, embedding in self.node_embeddings.items():
            representations[node_type] = embedding.weight

        return representations
