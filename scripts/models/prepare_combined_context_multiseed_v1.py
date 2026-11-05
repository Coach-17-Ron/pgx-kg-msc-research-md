from pathlib import Path

ROOT = Path("scripts/models")
SRC = ROOT / "combined_context_seed17_v1"
OUT = ROOT / "combined_context_multiseed_v1"

SEEDS = [17, 29, 43, 71, 101]
CONDITIONS = [
    "neither",
    "string_only",
    "reactome_only",
    "combined",
]

if OUT.exists():
    raise FileExistsError(OUT)

prepared = []

def replace_once(code, old, new):
    count = code.count(old)
    if count != 1:
        raise ValueError(
            f"Expected one match for {old!r}, found {count}"
        )
    return code.replace(old, new, 1)

for seed in SEEDS:
    for condition in CONDITIONS:
        src = SRC / f"{condition}.py"

        if not src.exists():
            raise FileNotFoundError(src)

        code = src.read_text()

        changes = [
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

        for old, new in changes:
            code = replace_once(code, old, new)

        # Remove seed-17-specific reference values.
        marker = 'print("\\nMolecular-only MLP seed 17 reference:")'
        ending = 'print("\\nNo test labels accessed.")'

        if marker not in code or ending not in code:
            raise ValueError(
                f"Unexpected reporting section: {src}"
            )

        start = code.index(marker)
        end = code.index(ending, start)
        code = code[:start] + code[end:]

        dst = OUT / f"{condition}_seed{seed}.py"
        compile(code, str(dst), "exec")
        prepared.append((dst, code))

OUT.mkdir(parents=True)

for dst, code in prepared:
    dst.write_text(code)
    print("CREATED:", dst)

print("\nSUCCESS: 20 model scripts generated.")
