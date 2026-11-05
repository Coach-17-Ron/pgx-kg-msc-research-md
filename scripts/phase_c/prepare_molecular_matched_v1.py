from pathlib import Path

ROOT = Path("scripts/phase_c")
OUT = ROOT / "molecular_matched_v1"
SEEDS = [17, 29, 43, 71, 101]

if OUT.exists():
    raise FileExistsError(OUT)

prepared = []

for seed in SEEDS:
    if seed == 17:
        src = ROOT / "train_molecular_legacy_compatible_v1.py"
    else:
        src = ROOT / f"train_molecular_legacy_seed{seed}_v1.py"

    if not src.exists():
        raise FileNotFoundError(src)

    code = src.read_text()

    old = 'for category in ("positive", "ambiguous"):'
    new = (
        'for category in '
        '("positive", "ambiguous", "explicit_negative"):'
    )

    assert code.count(old) == 1, (src, old)
    code = code.replace(old, new, 1)

    old_path = (
        f"molecular_legacy_compatible_v1/seed_{seed}"
    )
    new_path = f"molecular_matched_v1/seed_{seed}"

    assert code.count(old_path) == 1, (src, old_path)
    code = code.replace(old_path, new_path, 1)

    code = code.replace(
        "Sampler: positives + ambiguous excluded",
        "Sampler: positives + ambiguous + explicit negatives excluded"
    )

    # Update experiment identifiers for provenance.
    code = code.replace(
        "molecular_legacy_compatible_v1",
        "molecular_matched_v1"
    )

    dst = OUT / f"train_seed{seed}.py"
    compile(code, str(dst), "exec")
    prepared.append((dst, code))

OUT.mkdir(parents=True)

for dst, code in prepared:
    dst.write_text(code)
    print("CREATED:", dst)

print("SUCCESS: Five matched MLP scripts generated.")
