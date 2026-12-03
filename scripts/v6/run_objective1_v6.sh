#!/bin/bash
# Objective 1 rebuild, version 6: raw sources to model-ready graphs.
#
# Why a fresh root
# ----------------
# Every v5 build script refuses to overwrite its own output
# (FileExistsError). Rerunning in place therefore fails on the
# first step. Rather than edit twenty scripts to add a --force
# flag, this runner builds into a NEW project root and symlinks
# data/raw back to the original download. Nothing in the existing
# PGX_KG_V2 tree is modified, so the v5 results stay intact and
# citable while v6 is built beside them.
#
# Hardcoded snapshot tripwires
# ----------------------------
# The chain asserts fixed counts at many points, for example
# 6733 drug-gene labels, 12427 nodes and 122875 edges. Those
# encode the v5 source snapshot. If a source download has
# changed, the relevant step aborts and this runner reports which
# assertion fired. That is informative, not a defect: it means
# the rebuild is not reproducing the same inputs, and the counts
# in the dissertation would need revisiting.
#
# Network
# -------
# Step 15 queries PubChem. Run this on a node with outbound
# network access, or pass --skip-pubchem to reuse the recovered
# SMILES already present under data/processed.
#
# Usage
# -----
#   bash scripts/v6/run_objective1_v6.sh \
#       --root ~/PGX_KG_V6 \
#       --source ~/PGX_KG_V2 \
#       --repo ~/pgx-github-sync
#
#   bash scripts/v6/run_objective1_v6.sh --root ~/PGX_KG_V6 \
#       --source ~/PGX_KG_V2 --repo ~/pgx-github-sync --dry-run

set -euo pipefail

ROOT=""
SOURCE=""
REPO=""
DRY_RUN=0
SKIP_PUBCHEM=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)    ROOT="$2"; shift 2 ;;
        --source)  SOURCE="$2"; shift 2 ;;
        --repo)    REPO="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --skip-pubchem) SKIP_PUBCHEM=1; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$ROOT" || -z "$SOURCE" || -z "$REPO" ]]; then
    echo "Required: --root, --source, --repo" >&2
    exit 2
fi

ROOT="${ROOT/#\~/$HOME}"
SOURCE="${SOURCE/#\~/$HOME}"
REPO="${REPO/#\~/$HOME}"

# The source check happens after the dry-run block, so the plan
# can be inspected on a machine without the downloads.

# Ordered chain. Each entry: label|script
# Derived from the input/output dependencies of the v5 scripts.
STEPS=(
    "01_entity_registry|scripts/harmonisation/build_entity_registry.py"
    "02_drug_gene_labels|scripts/harmonisation/build_drug_gene_labels.py"
    "03_gene_mapping|scripts/harmonisation/map_clinpgx_to_string.py"
    "04_clinpgx_core|scripts/graph/build_clinpgx_graph.py"
    "05_string_restricted|scripts/graph/build_string_restricted.py"
    "06_clinpgx_string|scripts/graph/build_clinpgx_string_graph.py"
    "07_string_extended|scripts/graph/build_string_extended.py"
    "08_assemble_extended|scripts/graph/assemble_extended_graph.py"
    "09_reactome_layer|scripts/graph/build_reactome_layer.py"
    "10_assemble_reactome|scripts/graph/assemble_reactome_graph.py"
    "11_ssi_ddi_restricted|scripts/graph/build_ssi_ddi_restricted.py"
    "12_assemble_master|scripts/graph/assemble_ssi_ddi_graph.py"
    "13_molecular_eligibility|scripts/features/audit_v5_molecular_eligibility.py"
    "14_smiles_drugbank|scripts/features/recover_smiles_from_drugbank.py"
    "15_smiles_pubchem|scripts/features/recover_smiles_pubchem.py"
    "16_molecular_features|scripts/features/build_v5_molecular_features.py"
    "17_cold_splits|scripts/splits/build_v5_cold_splits.py"
    "18_supervision|scripts/splits/build_v5_supervision.py"
)

LOG_DIR="$ROOT/logs/v6/objective1"
STATUS="$ROOT/reports/v6/objective1_status.tsv"

banner() {
    echo
    echo "=================================================="
    echo "$1"
    echo "=================================================="
}

banner "OBJECTIVE 1 REBUILD (v6)"
echo "Fresh root : $ROOT"
echo "Source tree: $SOURCE"
echo "Scripts    : $REPO"
echo "Steps      : ${#STEPS[@]} plus split graphs"

if [[ $DRY_RUN -eq 1 ]]; then
    echo
    echo "DRY RUN. Planned order:"
    n=0
    for entry in "${STEPS[@]}"; do
        n=$((n + 1))
        printf "  %2d  %s\n" "$n" "${entry#*|}"
    done
    echo "  19  scripts/v6/build_split_graphs_v6.py --condition strict"
    echo "  20  scripts/v6/build_split_graphs_v6.py --condition connected"
    exit 0
fi

# --- workspace ------------------------------------------------
if [[ ! -d "$SOURCE/data/raw" ]]; then
    echo "No data/raw under $SOURCE" >&2
    exit 2
fi

if [[ -e "$ROOT" ]]; then
    echo "Refusing to reuse an existing root: $ROOT" >&2
    echo "Remove it or choose another --root." >&2
    exit 1
fi

mkdir -p "$ROOT" "$LOG_DIR" "$ROOT/reports/v6"
cd "$ROOT"

mkdir -p data
ln -s "$SOURCE/data/raw" "$ROOT/data/raw"
echo "Linked data/raw -> $SOURCE/data/raw"

cp -r "$REPO/scripts" "$ROOT/scripts"
echo "Copied scripts from $REPO"

printf "step\tscript\tstatus\tseconds\n" > "$STATUS"

# --- preflight ------------------------------------------------
banner "PREFLIGHT"
if ! python scripts/v6/preflight_sources_v6.py \
        --root "$ROOT" \
        --out reports/v6/preflight \
        2>&1 | tee "$LOG_DIR/00_preflight.log"; then
    echo
    echo "Preflight failed. Fix the missing sources before"
    echo "continuing; nothing has been built yet." >&2
    exit 1
fi

# --- chain ----------------------------------------------------
run_step() {
    local label="$1" script="$2"
    local log="$LOG_DIR/${label}.log"
    local start finish elapsed

    echo
    echo "--- $label : $script"
    start=$(date +%s)

    if python -u "$script" > "$log" 2>&1; then
        finish=$(date +%s)
        elapsed=$((finish - start))
        printf "%s\t%s\tok\t%s\n" \
            "$label" "$script" "$elapsed" >> "$STATUS"
        echo "    ok (${elapsed}s)  log: $log"
        return 0
    fi

    finish=$(date +%s)
    elapsed=$((finish - start))
    printf "%s\t%s\tFAILED\t%s\n" \
        "$label" "$script" "$elapsed" >> "$STATUS"

    echo
    echo "STEP FAILED: $label" >&2
    echo "Script: $script" >&2
    echo "Log   : $log" >&2
    echo >&2

    if grep -q "AssertionError" "$log"; then
        echo "An assertion fired. The failing line:" >&2
        grep -B2 "AssertionError" "$log" | tail -5 >&2
        echo >&2
        echo "These assertions pin the v5 source snapshot." >&2
        echo "A mismatch means the raw downloads differ from" >&2
        echo "the ones the v5 results were built on. Compare" >&2
        echo "reports/v6/preflight/source_files_v6.csv against" >&2
        echo "the v5 manifest before changing any assertion." >&2
    else
        tail -15 "$log" >&2
    fi
    return 1
}

for entry in "${STEPS[@]}"; do
    label="${entry%%|*}"
    script="${entry#*|}"

    if [[ "$label" == "15_smiles_pubchem" && $SKIP_PUBCHEM -eq 1 ]]; then
        echo
        echo "--- $label : skipped (--skip-pubchem)"
        printf "%s\t%s\tskipped\t0\n" \
            "$label" "$script" >> "$STATUS"
        continue
    fi

    if [[ ! -f "$script" ]]; then
        echo "Missing script: $script" >&2
        exit 1
    fi

    run_step "$label" "$script" || exit 1
done

# --- v6 split graphs ------------------------------------------
banner "SPLIT GRAPHS (both conditions)"

for condition in strict connected; do
    label="19_split_graphs_${condition}"
    log="$LOG_DIR/${label}.log"
    echo
    echo "--- $label"
    start=$(date +%s)
    if python -u scripts/v6/build_split_graphs_v6.py \
            --condition "$condition" > "$log" 2>&1; then
        elapsed=$(( $(date +%s) - start ))
        printf "%s\t%s\tok\t%s\n" \
            "$label" "build_split_graphs_v6.py" \
            "$elapsed" >> "$STATUS"
        echo "    ok (${elapsed}s)"
        grep -E "Chemical component" "$log" || true
    else
        printf "%s\t%s\tFAILED\t0\n" \
            "$label" "build_split_graphs_v6.py" >> "$STATUS"
        echo "FAILED. Log: $log" >&2
        tail -15 "$log" >&2
        exit 1
    fi
done

# --- summary --------------------------------------------------
banner "OBJECTIVE 1 COMPLETE"
column -t -s$'\t' "$STATUS"

echo
echo "Outputs under $ROOT:"
echo "  data/processed/clinpgx_v1"
echo "  data/processed/v5_molecular_features_v1"
echo "  data/splits/v5_cold_drug_v1"
echo "  data/splits/v5_supervision_v1"
echo "  artifacts/graphs/clinpgx_string_reactome_ddi_v1"
echo "  artifacts/split_graphs/v6_strict"
echo "  artifacts/split_graphs/v6_connected"
echo
echo "Status table: $STATUS"
echo "Logs        : $LOG_DIR"
echo
echo "Next: PyG tensor builds, then Objectives 2 and 3."
