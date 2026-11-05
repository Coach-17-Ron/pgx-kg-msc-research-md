from pathlib import Path

ROOT = Path("scripts/models")
OUT = ROOT / "generated_reactome_multiseed_v1"
SEEDS = [17, 29, 43, 71, 101]

SOURCES = {
    "reactome": ROOT / "reactome_ranker_seed17_v1.py",
    "no_pathway": ROOT / "no_pathway_ranker_seed17_v1.py",
}

def replace_once(code, old, new):
    count = code.count(old)
    if count != 1:
        raise ValueError(
            f"Expected once: {old!r}; found {count}"
        )
    return code.replace(old, new, 1)

assert not OUT.exists(), f"Output already exists: {OUT}"

prepared = []

for condition, src in SOURCES.items():
    if not src.exists():
        raise FileNotFoundError(src)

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
            )
        ]

        for old, new in replacements:
            code = replace_once(code, old, new)

        # Remove seed-17 reference scores only.
        marker = 'print("\\nMolecular-only MLP seed 17 reference:")'
        end_marker = 'print("\\nNo test labels accessed.")'

        if marker not in code or end_marker not in code:
            raise ValueError(
                f"Unexpected reference section in {src}"
            )

        start = code.index(marker)
        end = code.index(end_marker, start)
        code = code[:start] + code[end:]

        dst = OUT / f"{condition}_seed{seed}.py"
        compile(code, str(dst), "exec")
        prepared.append((dst, code))

OUT.mkdir(parents=True)

for dst, code in prepared:
    dst.write_text(code)
    print("CREATED:", dst)

print("\nSUCCESS: All 10 scripts generated.")
