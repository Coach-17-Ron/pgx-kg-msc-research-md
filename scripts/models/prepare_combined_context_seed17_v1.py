from pathlib import Path

SOURCE = Path(
    "scripts/models/reactome_ranker_seed17_v1.py"
)
OUT = Path("scripts/models/combined_context_seed17_v1")

assert SOURCE.exists(), SOURCE
assert not OUT.exists(), f"Refusing overwrite: {OUT}"

original = SOURCE.read_text()

# Replace the old Reactome-only graph setup.
start_marker = "# Reactome Gene -> Pathway membership."
end_marker = "gene_lookup = {"

assert original.count(start_marker) == 1
assert original.count(end_marker) == 1

start = original.index(start_marker)
end = original.index(end_marker, start)

new_setup = '''# STRING and Reactome biological contexts.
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

string_forward = graph[
    ("Gene", "STRING_functional", "Gene")
].edge_index.to(device)

string_reverse = graph[
    ("Gene", "reverse_STRING_functional", "Gene")
].edge_index.to(device)

string_edges = torch.cat(
    [string_forward, string_reverse], dim=1
)

string_src = string_edges[0]
string_dst = string_edges[1]

string_degree = torch.bincount(
    string_dst, minlength=n_genes
).clamp(min=1).float().to(device)

edge_index = membership

'''

code = original[:start] + new_setup + original[end:]

# Replace the gene-context calculation only.
start_marker = "if USE_PATHWAYS:"
end_marker = "candidate_z = gene_z[candidate_ids]"

assert code.count(start_marker) == 1
assert code.count(end_marker) == 1

start = code.index(start_marker)
end = code.index(end_marker, start)

new_forward = '''context = original

        if USE_STRING:
            string_sum = original.new_zeros(
                (n_genes, DIM)
            )
            string_sum.index_add_(
                0, string_dst, original[string_src]
            )
            string_context = (
                string_sum / string_degree[:, None]
            )

            # No-neighbour genes retain their own features.
            has_string = torch.bincount(
                string_dst, minlength=n_genes
            ).to(device) > 0

            string_context = torch.where(
                has_string[:, None],
                string_context,
                original
            )

            context = context + 0.5 * (
                string_context - original
            )

        if USE_PATHWAYS:
            path_sum = original.new_zeros(
                (n_pathways, DIM)
            )
            path_sum.index_add_(
                0, path_dst, original[gene_src]
            )
            path_z = path_sum / path_degree[:, None]

            gene_sum = original.new_zeros(
                (n_genes, DIM)
            )
            gene_sum.index_add_(
                0, gene_src, path_z[path_dst]
            )

            pathway_context = (
                gene_sum / gene_degree[:, None]
            )

            has_pathway = torch.bincount(
                gene_src, minlength=n_genes
            ).to(device) > 0

            pathway_context = torch.where(
                has_pathway[:, None],
                pathway_context,
                original
            )

            context = context + 0.5 * (
                pathway_context - original
            )

        propagated = self.gcn(context)
        gene_z = original + 0.5 * F.relu(propagated)
        '''

code = code[:start] + new_forward + code[end:]

# Generate the four configurations.
conditions = {
    "neither": (False, False),
    "string_only": (True, False),
    "reactome_only": (False, True),
    "combined": (True, True),
}

prepared = []

for name, (use_string, use_pathways) in conditions.items():
    variant = code

    assert variant.count("USE_PATHWAYS = True") == 1

    variant = variant.replace(
        "USE_PATHWAYS = True",
        f"USE_STRING = {use_string}\n"
        f"USE_PATHWAYS = {use_pathways}",
        1
    )

    variant = variant.replace(
        "=== REACTOME RANKER ===",
        f"=== COMBINED CONTEXT: {name.upper()} ==="
    )

    variant = variant.replace(
        'print("Reactome memberships:", edge_index.shape[1])',
        'print("Reactome enabled:", USE_PATHWAYS)\n'
        'print("STRING enabled:", USE_STRING)'
    )

    dst = OUT / f"{name}.py"
    compile(variant, str(dst), "exec")
    prepared.append((dst, variant))

OUT.mkdir(parents=True)

for path, variant in prepared:
    path.write_text(variant)
    print("CREATED:", path)

print("\nSUCCESS: Four combined-context models compiled.")
