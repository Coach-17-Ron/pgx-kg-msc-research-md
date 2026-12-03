"""Preflight inventory of raw and derived inputs, version 6.

Why this script exists
----------------------
The v6 rebuild regenerates Objectives 1 to 4 from the original
source downloads. Those downloads are not in the repository
(data/raw and data/processed are gitignored), so the rebuild can
only be reproduced by someone who holds the same files.

This script records exactly which files a rebuild started from:
path, byte size, modification time and SHA-256. That manifest is
committed, so a later reader can tell whether their copy of
ClinPGx, STRING, Reactome or SSI-DDI is the one these results
were built on. It also pins the interpreter and the package
versions the pipeline depends on.

It reads only. It builds nothing and overwrites nothing except
its own output directory.

What counts as a failure
------------------------
A required source that is absent or empty stops the run with a
non-zero exit status, so the rebuild cannot silently proceed on a
partial download. Optional sources are reported as absent and do
not stop anything.

Usage
-----
    python scripts/v6/preflight_sources_v6.py

    python scripts/v6/preflight_sources_v6.py \
        --out reports/v6/preflight

Run this from the project root, before any other v6 script.
"""

import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path

CHUNK = 1 << 20

# Logical name, path, required, and what the rebuild needs it for.
SOURCES = [
    (
        "clinpgx_raw",
        "data/raw/clinpgx",
        True,
        "ClinPGx download: chemicals, genes, variants, "
        "relationships and phenotype annotations",
    ),
    (
        "string_raw",
        "data/raw/string",
        True,
        "STRING protein links and alias files",
    ),
    (
        "reactome_raw",
        "data/raw/reactome",
        True,
        "Reactome gene-to-pathway mappings",
    ),
    (
        "ssi_ddi_raw",
        "data/raw/ssi_ddi/source/data",
        True,
        "SSI-DDI distribution, including drug_smiles.csv",
    ),
    (
        "clinpgx_processed",
        "data/processed/clinpgx_v1",
        False,
        "Harmonised ClinPGx labels from the v5 run; "
        "rebuilt by Objective 1, kept for comparison",
    ),
    (
        "gene_mapping",
        "data/processed/gene_mapping",
        False,
        "ClinPGx-to-STRING gene mapping from the v5 run",
    ),
    (
        "molecular_features",
        "data/processed/v5_molecular_features_v1",
        False,
        "Morgan fingerprints and descriptors from the v5 run",
    ),
    (
        "master_graph",
        "artifacts/graphs/clinpgx_string_reactome_ddi_v1",
        False,
        "Assembled v5 master graph; v6 rebuilds this",
    ),
    (
        "drug_disjoint_splits",
        "data/splits/v5_cold_drug_v1",
        False,
        "Five drug-disjoint splits. PRODUCED by step 17 of "
        "the rebuild, so absent in a fresh root",
    ),
    (
        "supervision_labels",
        "data/splits/v5_supervision_v1",
        False,
        "Per-seed labels. PRODUCED by step 18",
    ),
]

# Outputs of the rebuild rather than inputs to it.
SPLIT_OUTPUTS = frozenset(
    {"drug_disjoint_splits", "supervision_labels"}
)

PACKAGES = (
    "torch",
    "torch_geometric",
    "rdkit",
    "pandas",
    "numpy",
    "scipy",
)


def digest(path):
    """Stream a SHA-256 so large downloads do not load into RAM."""
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            sha.update(block)
    return sha.hexdigest()


def git_commit(directory):
    """Resolve a checked-out commit without running git.

    data/raw/ssi_ddi/source is a clone, so its commit is the only
    version identifier that source has. Returns None when the
    directory is not a working tree.
    """
    head = directory / ".git" / "HEAD"
    if not head.is_file():
        return None

    text = head.read_text().strip()
    if not text.startswith("ref:"):
        return text or None

    ref = text.split(" ", 1)[1].strip()

    loose = directory / ".git" / ref
    if loose.is_file():
        return loose.read_text().strip()

    packed = directory / ".git" / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if line.startswith(("#", "^")):
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].strip() == ref:
                return parts[0].strip()
    return None


def describe_file(path, root):
    stat = path.stat()
    return {
        "path": str(path.relative_to(root)),
        "bytes": stat.st_size,
        "modified_utc": dt.datetime.fromtimestamp(
            stat.st_mtime, dt.timezone.utc
        ).isoformat(timespec="seconds"),
        "sha256": digest(path),
    }


def inventory(name, relative, required, purpose, root):
    """Describe one logical source, file by file."""
    target = root / relative
    record = {
        "source": name,
        "path": relative,
        "required": required,
        "purpose": purpose,
        "present": target.exists(),
        "files": [],
        "total_bytes": 0,
        "problems": [],
    }

    if not target.exists():
        if required:
            record["problems"].append("required source is absent")
        return record

    if target.is_file():
        candidates = [target]
    else:
        # Git internals are skipped: hashing a pack file and
        # twenty sample hooks adds noise, and the commit below
        # is the version identifier that actually matters.
        candidates = sorted(
            p for p in target.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and ".git" not in p.parts
        )
        # A working tree may enclose the inventoried path rather
        # than sit inside it: data/raw/ssi_ddi/source/data is a
        # subdirectory of the clone, not the clone itself.
        trees = {
            d.parent for d in target.rglob(".git") if d.is_dir()
        }
        for parent in [target, *target.parents]:
            if root not in parent.parents and parent != root:
                break
            if (parent / ".git").is_dir():
                trees.add(parent)

        for working_tree in sorted(trees):
            commit = git_commit(working_tree)
            if commit:
                record.setdefault("git_commits", {})[
                    str(working_tree.relative_to(root))
                ] = commit

    if not candidates:
        record["problems"].append("source directory is empty")
        return record

    for path in candidates:
        entry = describe_file(path, root)
        if entry["bytes"] == 0:
            record["problems"].append(
                f"zero-byte file: {entry['path']}"
            )
        record["files"].append(entry)

    record["total_bytes"] = sum(
        f["bytes"] for f in record["files"]
    )
    return record


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            module = __import__(name)
        except ImportError:
            versions[name] = None
            continue
        versions[name] = getattr(
            module, "__version__", "unknown"
        )
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default=".",
        help="Project root. Default: current directory.",
    )
    parser.add_argument(
        "--out", default="reports/v6/preflight",
        help="Where to write the manifest.",
    )
    parser.add_argument(
        "--require-splits",
        action="store_true",
        help=(
            "Treat the split and supervision "
            "directories as required. Use when running "
            "a downstream stage on its own."
        ),
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("V6 PREFLIGHT: SOURCE INVENTORY")
    print("=" * 64)
    print(f"Project root: {root}\n")

    records = []
    for name, relative, required, purpose in SOURCES:
        if name in SPLIT_OUTPUTS and args.require_splits:
            required = True
        record = inventory(
            name, relative, required, purpose, root
        )
        records.append(record)

        mark = "ok" if not record["problems"] else "PROBLEM"
        if not record["present"] and not record["required"]:
            mark = "absent (optional)"

        print(
            f"{name:<22} {mark:<18} "
            f"{len(record['files']):>5} files  "
            f"{record['total_bytes'] / 1e6:>10.1f} MB"
        )
        for problem in record["problems"]:
            print(f"    - {problem}")

    env = environment()
    print(f"\nPython {env['python']} on {env['platform']}")
    for name, version in env["packages"].items():
        print(f"  {name:<18} {version or 'NOT INSTALLED'}")

    manifest = {
        "generated_utc": dt.datetime.now(
            dt.timezone.utc
        ).isoformat(timespec="seconds"),
        "project_root": str(root),
        "environment": env,
        "sources": records,
    }

    manifest_path = out_dir / "source_inventory_v6.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    # A flat per-file listing, easier to diff than nested JSON.
    lines = ["source,path,bytes,modified_utc,sha256"]
    for record in records:
        for entry in record["files"]:
            lines.append(
                f"{record['source']},{entry['path']},"
                f"{entry['bytes']},{entry['modified_utc']},"
                f"{entry['sha256']}"
            )
    (out_dir / "source_files_v6.csv").write_text(
        "\n".join(lines) + "\n"
    )

    blocking = [
        r for r in records
        if r["required"] and r["problems"]
    ]

    print(f"\nWrote {manifest_path}")
    print(f"Wrote {out_dir / 'source_files_v6.csv'}")

    if blocking:
        print(
            "\nPREFLIGHT FAILED. Required sources missing or "
            "unreadable:"
        )
        for record in blocking:
            print(f"  {record['source']}: {record['path']}")
        return 1

    print("\nPREFLIGHT PASSED. Objective 1 rebuild can start.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
