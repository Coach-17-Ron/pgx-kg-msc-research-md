from pathlib import Path

ROOT = Path("scripts/models")
SOURCE = ROOT / "generated_string_ablation_v1"
OUTPUT = ROOT / "generated_randomized_string_v1"

SEEDS = [17, 29, 43, 71, 101]
REPEATS = [1, 2, 3]

old = """edge_index = torch.cat(
    [forward, reverse], dim=1
).to(device)"""

assert not OUTPUT.exists(), f"Refusing overwrite: {OUTPUT}"

generated = []

for seed in SEEDS:
    src = SOURCE / f"string_seed{seed}.py"
    assert src.exists(), src

    original = src.read_text()
    assert original.count(old) == 1, src

    for repeat in REPEATS:
        random_seed = 202600 + seed * 10 + repeat

        new = f"""# Randomized gene-to-network assignment.
generator = torch.Generator(device="cpu")
generator.manual_seed({random_seed})

permutation = torch.randperm(
    n_genes, generator=generator
)

original_edges = torch.cat(
    [forward, reverse], dim=1
)
edge_index = permutation[original_edges].to(device)

print("Network permutation seed:", {random_seed})
"""

        code = original.replace(old, new, 1)

        code = code.replace(
            "=== STRING-GCN MOLECULAR RANKER ===",
            "=== RANDOMIZED STRING-GCN ==="
        )

        dst = OUTPUT / f"random_seed{seed}_repeat{repeat}.py"
        compile(code, str(dst), "exec")
        generated.append((dst, code))

OUTPUT.mkdir(parents=True)

for path, code in generated:
    path.write_text(code)
    print("CREATED:", path)

print(f"\nSUCCESS: {len(generated)} scripts created.")
