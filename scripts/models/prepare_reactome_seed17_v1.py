from pathlib import Path

src = Path("scripts/models/string_gcn_ranker_seed17_v1.py")
assert src.exists(), src

original = src.read_text()

old_edges = """# Only STRING gene-gene evidence is used.
forward = graph[
    ("Gene", "STRING_functional", "Gene")
].edge_index

reverse = graph[
    ("Gene", "reverse_STRING_functional", "Gene")
].edge_index

edge_index = torch.cat(
    [forward, reverse], dim=1
).to(device)"""

new_edges = """# Reactome Gene -> Pathway membership.
membership = graph[
    ("Gene", "Reactome_membership", "Pathway")
].edge_index.to(device)

gene_src = membership[0]
path_dst = membership[1]
n_pathways = graph["Pathway"].num_nodes

gene_degree = torch.bincount(
    gene_src, minlength=n_genes
).clamp(min=1).float().to(device)

path_degree = torch.bincount(
    path_dst, minlength=n_pathways
).clamp(min=1).float().to(device)

edge_index = membership"""

old_layer = """self.gcn = GCNConv(
            DIM, DIM, add_self_loops=True
        )"""

new_layer = """self.gcn = nn.Linear(
            DIM, DIM, bias=True
        )"""

old_forward = """propagated = self.gcn(original, edge_index)

        # Residual connection preserves gene-specific
        # information when network connectivity is sparse.
        gene_z = original + 0.5 * F.relu(propagated)"""

new_forward_template = """if USE_PATHWAYS:
            # Mean gene representation per pathway.
            path_sum = original.new_zeros(
                (n_pathways, DIM)
            )
            path_sum.index_add_(
                0, path_dst, original[gene_src]
            )
            path_z = path_sum / path_degree[:, None]

            # Mean pathway representation per gene.
            gene_sum = original.new_zeros(
                (n_genes, DIM)
            )
            gene_sum.index_add_(
                0, gene_src, path_z[path_dst]
            )
            context = gene_sum / gene_degree[:, None]
        else:
            # Matched no-pathway control.
            # Same learned linear transformation,
            # but without neighbour aggregation.
            context = original

        propagated = self.gcn(context)
        gene_z = original + 0.5 * F.relu(propagated)"""

replacements = [
    (old_edges, new_edges),
    (old_layer, new_layer),
    (old_forward, new_forward_template),
    (
        'print("STRING directed edges:", edge_index.shape[1])',
        'print("Reactome memberships:", edge_index.shape[1])'
    ),
]

for old, new in replacements:
    if original.count(old) != 1:
        raise ValueError(
            f"Expected one occurrence, found "
            f"{original.count(old)}: {old[:65]!r}"
        )
    original = original.replace(old, new, 1)

for use_pathways, name in [
    (True, "reactome"),
    (False, "no_pathway")
]:
    dst = Path(
        f"scripts/models/{name}_ranker_seed17_v1.py"
    )

    if dst.exists():
        raise FileExistsError(dst)

    code = original.replace(
        "SEED = 17",
        f"USE_PATHWAYS = {use_pathways}\nSEED = 17",
        1
    )

    code = code.replace(
        "=== STRING-GCN MOLECULAR RANKER ===",
        f"=== {name.upper()} RANKER ==="
    )

    code = code.replace(
        "STRING-GCN prototype completed.",
        f"{name} prototype completed."
    )

    compile(code, str(dst), "exec")
    dst.write_text(code)

    print("CREATED:", dst)

print("SUCCESS: Reactome and matched control scripts ready.")
