from pathlib import Path

ROOT = Path("scripts/models")
OUT = ROOT / "generated_string_ablation_v1"
SEEDS = [17, 29, 43, 71, 101]

SOURCES = {
    "string": ROOT / "string_gcn_ranker_seed17_v1.py",
    "no_neighbour": ROOT / "no_neighbour_gcn_seed17_v1.py",
}

def replace_exact(code, old, new):
    count = code.count(old)
    if count != 1:
        raise ValueError(
            f"Expected one occurrence of {old!r}; got {count}"
        )
    return code.replace(old, new, 1)

OUT.mkdir(parents=True, exist_ok=True)

# Preflight: refuse partial regeneration or overwrites.
for name, src in SOURCES.items():
    if not src.exists():
        raise FileNotFoundError(src)
    for seed in SEEDS:
        dst = OUT / f"{name}_seed{seed}.py"
        if dst.exists():
            raise FileExistsError(dst)

generated = []

for name, src in SOURCES.items():
    original = src.read_text()

    for seed in SEEDS:
        code = original

        replacements = [
            ("SEED = 17", f"SEED = {seed}"),
            (
                "v5_conservative_seed17_v2",
                f"v5_conservative_seed{seed}_v2"
            ),
            (
                "v5_conservative_seed17_supervision_v1",
                f"v5_conservative_seed{seed}_supervision_v1"
            ),
            ("seed_17.csv", f"seed_{seed}.csv"),
            (
                "assert len(train_pos) == 3483",
                "assert len(train_pos) > 0"
            ),
        ]

        for old, new in replacements:
            code = replace_exact(code, old, new)

        # Remove old reference scores; these differ by seed.
        marker = 'print("\\nMolecular-only MLP seed 17 reference:")'
        end_marker = 'print("\\nNo test labels accessed.")'

        if marker not in code or end_marker not in code:
            raise ValueError("Reference reporting section not found")

        start = code.index(marker)
        end = code.index(end_marker, start)

        code = code[:start] + code[end:]

        dst = OUT / f"{name}_seed{seed}.py"
        compile(code, str(dst), "exec")
        generated.append((dst, code))

for dst, code in generated:
    dst.write_text(code)
    print("CREATED:", dst)

print("\nSUCCESS: All 10 scripts compiled.")
