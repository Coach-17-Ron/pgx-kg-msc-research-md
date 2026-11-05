from pathlib import Path

src = Path("scripts/phase_c/train_rgcn_v1.py")
dst = Path("scripts/phase_c/train_hgt_v1.py")

assert src.exists(), src
assert not dst.exists(), f"Refusing overwrite: {dst}"

code = src.read_text()

def replace_once(old, new):
    global code
    count = code.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected one occurrence, found {count}: {old!r}"
        )
    code = code.replace(old, new, 1)

replace_once(
    "from torch_geometric.nn import RGCNConv",
    "from torch_geometric.nn import HGTConv"
)

start = code.index("class RGCNRanker(nn.Module):")
end = code.index("\n\ndef main():", start)

new_class = '''
class HGTRanker(nn.Module):
    def __init__(self, counts, metadata, n_candidates):
        super().__init__()

        self.encoder = HeterogeneousNodeEncoder(
            counts, dim=DIM
        )

        self.hgt = HGTConv(
            in_channels=DIM,
            out_channels=DIM,
            metadata=metadata,
            heads=4
        )

        self.gene_bias = nn.Parameter(
            torch.zeros(n_candidates)
        )

    def forward(
        self, drug_ids, molecular_x, available,
        edge_dict, candidate_ids
    ):
        representations = self.encoder(
            molecular_x, available
        )

        messages = self.hgt(
            representations, edge_dict
        )

        drug_z = representations["Chemical"][drug_ids]

        gene_message = messages.get("Gene")

        if gene_message is None:
            gene_z = representations["Gene"]
        else:
            gene_z = (
                representations["Gene"]
                + 0.5 * F.relu(gene_message)
            )

        gene_z = gene_z[candidate_ids]

        return drug_z @ gene_z.T + self.gene_bias
'''

code = code[:start] + new_class + code[end:]

replace_once(
    '''    if args.condition == "no_edges":
        edge_index = edge_index[:, :0]
        edge_type = edge_type[:0]
''',
    '''    if args.condition == "no_edges":
        edge_index = edge_index[:, :0]
        edge_type = edge_type[:0]

    # Convert global node indices back into the
    # heterogeneous node-local edge representation.
    edge_dict = {}

    for relation_id, relation in enumerate(relations):
        src, _, dst = relation
        ei = edge_index[
            :, edge_type == relation_id
        ].clone()

        ei[0] -= offsets[src]
        ei[1] -= offsets[dst]

        edge_dict[relation] = ei
'''
)

replace_once(
    '''    model = RGCNRanker(
        counts, len(relations), len(candidate_ids)
    ).to(device)''',
    '''    model = HGTRanker(
        counts, graph.metadata(), len(candidate_ids)
    ).to(device)'''
)

# Two model calls: training and validation.
old = '''                edge_index, edge_type,
                candidate_ids, offsets'''
new = '''                edge_dict, candidate_ids'''

if code.count(old) != 2:
    raise RuntimeError(
        f"Expected 2 model calls; found {code.count(old)}"
    )

code = code.replace(old, new)

replace_once(
    'Path("artifacts/phase_c/rgcn_v1")',
    'Path("artifacts/phase_c/hgt_v1")'
)

replace_once(
    '"=== PHASE C RGCN TRAINER ==="',
    '"=== PHASE C HGT TRAINER ==="'
)

replace_once(
    '"experiment": "rgcn_v1"',
    '"experiment": "hgt_v1"'
)

replace_once(
    '"SUCCESS: RGCN training completed."',
    '"SUCCESS: HGT training completed."'
)

compile(code, str(dst), "exec")
dst.write_text(code)

print("CREATED:", dst)
print("Architecture: HGTConv")
print("Node embedding dimension: 128")
print("Attention heads: 4")
print("Relations: 22")
print("Ranking and validation protocol: retained")
print("Original RGCN trainer: preserved")
print("SUCCESS: HGT trainer compiled.")
