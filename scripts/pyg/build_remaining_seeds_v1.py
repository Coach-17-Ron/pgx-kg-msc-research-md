from pathlib import Path
import hashlib
import subprocess
import sys
import pandas as pd
import torch

SEEDS = [29, 43, 71, 101]

GRAPH_SOURCE = Path(
    "scripts/pyg/build_seed17_heterodata_v2.py"
)
SUP_SOURCE = Path(
    "scripts/pyg/build_seed17_supervision_v1.py"
)

GENERATED = Path("scripts/pyg/generated_v1")
ROOT = Path("artifacts/pyg")

def replace_once(code, old, new):
    count = code.count(old)
    if count != 1:
        raise ValueError(
            f"Expected one occurrence of {old!r}; found {count}"
        )
    return code.replace(old, new, 1)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generate(source, destination, replacements):
    if destination.exists():
        raise FileExistsError(destination)

    code = source.read_text()

    for old, new in replacements:
        code = replace_once(code, old, new)

    compile(code, str(destination), "exec")
    destination.write_text(code)
    return destination

def run(path):
    print(f"\nRunning {path}", flush=True)
    subprocess.run(
        [sys.executable, str(path)],
        check=True
    )

def verify(seed, graph_dir, supervision_dir, reference_hash):
    graph_file = graph_dir / "heterodata.pt"
    supervision_file = supervision_dir / "supervision.pt"
    index_file = graph_dir / "node_index.csv"

    assert graph_file.exists()
    assert supervision_file.exists()
    assert index_file.exists()

    # All seeds must use identical node ordering.
    assert digest(index_file) == reference_hash, (
        f"Node index differs for seed {seed}"
    )

    graph = torch.load(
        graph_file,
        map_location="cpu",
        weights_only=False
    )

    sup = torch.load(
        supervision_file,
        map_location="cpu",
        weights_only=False
    )

    assert sum(
        graph[t].num_nodes for t in graph.node_types
    ) == 12427

    assert graph["Chemical"].num_nodes == 1341
    assert graph["Gene"].num_nodes == 4555

    assert int(
        graph["Chemical"].molecular_feature_available.sum()
    ) == 947

    assert len(sup["candidate_gene_local_ids"]) == 1717

    for partition in ["train", "validation"]:
        for category in [
            "positive", "explicit_negative", "ambiguous"
        ]:
            key = f"{partition}_{category}"
            pairs = sup[key]

            assert pairs.ndim == 2
            assert pairs.shape[0] == 2

            if pairs.numel():
                assert pairs[0].min() >= 0
                assert pairs[0].max() < 1341
                assert pairs[1].min() >= 0
                assert pairs[1].max() < 4555

    assert not any(
        name.startswith("test_")
        for name in sup
    )

    source_edges = pd.read_csv(
        "artifacts/split_graphs/"
        "v5_cold_drug_conservative_v1/"
        f"seed_{seed}/training_message_passing_edges.csv",
        usecols=["edge_id"]
    )

    message_edges = sum(
        graph[t].edge_index.shape[1]
        for t in graph.edge_types
    )

    assert message_edges == 2 * len(source_edges)

    print(f"\n=== SEED {seed} VERIFICATION ===")
    print("Nodes: 12427")
    print("Molecular-feature chemicals: 947")
    print("Candidate genes: 1717")
    print("Source edges:", len(source_edges))
    print("Directed message edges:", message_edges)
    print("Node indexing: MATCHES SEED 17")
    print("Test supervision included: NO")
    print("Status: PASS")

def main():
    assert GRAPH_SOURCE.exists(), GRAPH_SOURCE
    assert SUP_SOURCE.exists(), SUP_SOURCE

    reference = ROOT / (
        "v5_conservative_seed17_v2/node_index.csv"
    )
    assert reference.exists()

    reference_hash = digest(reference)

    GENERATED.mkdir(parents=True, exist_ok=True)

    graph_src = GRAPH_SOURCE.read_text()
    sup_src = SUP_SOURCE.read_text()

    # Check source templates before creating outputs.
    assert "SEED = 17" in graph_src
    assert "SEED = 17" in sup_src

    for seed in SEEDS:
        graph_dir = ROOT / f"v5_conservative_seed{seed}_v2"
        supervision_dir = ROOT / (
            f"v5_conservative_seed{seed}_supervision_v1"
        )

        if graph_dir.exists() or supervision_dir.exists():
            raise FileExistsError(
                f"Seed {seed} output exists; inspect before retrying"
            )

        graph_script = GENERATED / (
            f"build_heterodata_seed{seed}.py"
        )
        sup_script = GENERATED / (
            f"build_supervision_seed{seed}.py"
        )

        generate(
            GRAPH_SOURCE,
            graph_script,
            [
                ("SEED = 17", f"SEED = {seed}"),
                (
                    'OUT = Path("artifacts/pyg/'
                    'v5_conservative_seed17_v2")',
                    f'OUT = Path("{graph_dir}")'
                )
            ]
        )

        generate(
            SUP_SOURCE,
            sup_script,
            [
                ("SEED = 17", f"SEED = {seed}"),
                (
                    'PYG = Path("artifacts/pyg/'
                    'v5_conservative_seed17_v2")',
                    f'PYG = Path("{graph_dir}")'
                ),
                (
                    'OUT = Path("artifacts/pyg/'
                    'v5_conservative_seed17_supervision_v1")',
                    f'OUT = Path("{supervision_dir}")'
                )
            ]
        )

        run(graph_script)
        run(sup_script)

        verify(
            seed, graph_dir, supervision_dir,
            reference_hash
        )

    print("\n=== FINAL RESULT ===")
    print("All four additional seeds prepared.")
    print("Five-seed PyG dataset preparation complete.")

if __name__ == "__main__":
    main()
