from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import json
import re

ROOT = Path.cwd().resolve()
OUT = ROOT / "artifacts/phase_c/provenance_code_inventory_v1.json"

SEARCH_DIRS = [
    "scripts", "src", "notebooks", "config", "configs"
]

SUFFIXES = {".py", ".sh", ".slurm", ".yaml", ".yml", ".json"}
EXCLUDE_DIRS = {
    ".git", ".venv", "venv", "__pycache__",
    "site-packages", "node_modules"
}

PATTERNS = {
    "clinpgx_source": r"clinpgx|pharmgkb|clinical.annotation|variant.annotation",
    "target_labels": r"train_positive|validation_positive|test_positive|drug_gene|chemical_gene|supervision",
    "split_logic": r"drug.disjoint|train_drug|validation_drug|test_drug|group.shuffle|groupkfold",
    "graph_construction": r"edge_index|edge_type|heterodata|add_edge|reverse_|relation_vocabulary",
    "masking": r"mask|held.out|remove.*edge|filter.*edge|leakage",
    "provenance": r"source_id|publication|evidence|pmid|provenance|annotation_id",
}

compiled = {
    key: re.compile(pattern, re.IGNORECASE)
    for key, pattern in PATTERNS.items()
}

files = []

for folder in SEARCH_DIRS:
    directory = ROOT / folder
    if not directory.is_dir():
        continue

    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        # Prevent large structured data files from flooding the audit.
        if path.stat().st_size > 2_000_000:
            continue
        files.append(path)

files = sorted(set(files))
inventory = []

for path in files:
    try:
        lines = path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    except OSError:
        continue

    hits = defaultdict(list)

    for number, line in enumerate(lines, start=1):
        for category, pattern in compiled.items():
            if pattern.search(line):
                hits[category].append(number)

    if not hits:
        continue

    inventory.append({
        "file": str(path.relative_to(ROOT)),
        "line_count": len(lines),
        "matches": dict(hits),
        "category_counts": {
            category: len(numbers)
            for category, numbers in hits.items()
        }
    })

# Rank files by relevance to original construction and splits.
priority = {
    "clinpgx_source": 5,
    "target_labels": 5,
    "split_logic": 5,
    "masking": 4,
    "provenance": 3,
    "graph_construction": 2,
}

for item in inventory:
    item["priority_score"] = sum(
        min(count, 10) * priority[category]
        for category, count in item["category_counts"].items()
    )

inventory.sort(
    key=lambda item: (-item["priority_score"], item["file"])
)

report = {
    "audit": "phase_c14_provenance_code_inventory_v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "repository_root": str(ROOT),
    "files_scanned": len(files),
    "files_with_matches": len(inventory),
    "test_labels_loaded": False,
    "scope": "Source-code text search only",
    "files": inventory,
}

OUT.write_text(json.dumps(report, indent=2) + "\n")

print("=== PHASE C14: PIPELINE PROVENANCE INVENTORY ===")
print("Files scanned:", len(files))
print("Files with matches:", len(inventory))
print("Test labels loaded: NO")
print()

print("=== TOP RELEVANT FILES ===")
for item in inventory[:25]:
    categories = ", ".join(
        f"{key}={value}"
        for key, value in item["category_counts"].items()
    )
    print(
        f"{item['file']}\n"
        f"  priority={item['priority_score']} | {categories}"
    )

print("\n=== HIGH-PRIORITY CLINPGX / SPLIT LOCATIONS ===")
shown = 0
for item in inventory:
    if shown >= 20:
        break
    relevant = (
        item["matches"].get("clinpgx_source", [])
        + item["matches"].get("split_logic", [])
    )
    if not relevant:
        continue
    print(
        f"{item['file']}: "
        f"lines {sorted(set(relevant))[:20]}"
    )
    shown += 1

print("\nReport:", OUT.relative_to(ROOT))
print("SUCCESS: Read-only provenance inventory completed.")
