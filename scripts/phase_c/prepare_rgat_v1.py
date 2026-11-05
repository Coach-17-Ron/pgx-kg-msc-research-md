from pathlib import Path

src = Path("scripts/phase_c/train_rgcn_v1.py")
dst = Path("scripts/phase_c/train_rgat_v1.py")

assert src.exists(), src
assert not dst.exists(), f"Refusing overwrite: {dst}"

code = src.read_text()

changes = [
    (
        "from torch_geometric.nn import RGCNConv",
        "from torch_geometric.nn import RGATConv"
    ),
    (
        "class RGCNRanker(nn.Module):",
        "class RGATRanker(nn.Module):"
    ),
    (
        """self.rgcn = RGCNConv(
            DIM, DIM,
            num_relations=n_relations,
            num_bases=4,
            root_weight=True
        )""",
        """self.rgcn = RGATConv(
            DIM, DIM,
            num_relations=n_relations,
            num_bases=4,
            heads=1,
            concat=False,
            attention_mechanism="across-relation",
            attention_mode="additive-self-attention",
            dropout=0.0
        )"""
    ),
    (
        "model = RGCNRanker(",
        "model = RGATRanker("
    ),
    (
        'Path("artifacts/phase_c/rgcn_v1")',
        'Path("artifacts/phase_c/rgat_v1")'
    ),
    (
        '"=== PHASE C RGCN TRAINER ==="',
        '"=== PHASE C RGAT TRAINER ==="'
    ),
    (
        '"experiment": "rgcn_v1"',
        '"experiment": "rgat_v1"'
    ),
    (
        '"SUCCESS: RGCN training completed."',
        '"SUCCESS: RGAT training completed."'
    )
]

for old, new in changes:
    count = code.count(old)
    if count != 1:
        raise ValueError(
            f"Expected exactly one match for {old!r}; "
            f"found {count}"
        )
    code = code.replace(old, new, 1)

compile(code, str(dst), "exec")
dst.write_text(code)

print("CREATED:", dst)
print("Architecture: RGATConv, 128 dimensions")
print("Relation types: 22")
print("Attention: across-relation, one head")
print("Basis matrices: 4")
print("Training protocol: unchanged")
print("SUCCESS: RGAT trainer compiled.")
