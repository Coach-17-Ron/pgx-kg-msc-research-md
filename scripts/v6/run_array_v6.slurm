#!/bin/bash
#SBATCH --job-name=PGX_V6
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/v6/runs/task_%A_%a.out
#SBATCH --error=logs/v6/runs/task_%A_%a.err

set -euo pipefail

PROJECT="${PGX_V6_ROOT:-$HOME/PGX_KG_V6}"
VENV="${PGX_V6_VENV:-$HOME/MLPKGA007_MSC_clean/.venv-pyg-p100}"
MANIFEST="${PGX_V6_MANIFEST:-reports/v6/run_manifest.csv}"

cd "$PROJECT"
source "$VENV/bin/activate"

mkdir -p logs/v6/runs

ROW=$(awk -F, -v want="$SLURM_ARRAY_TASK_ID" \
    'NR > 1 && $1 == want { print; exit }' "$MANIFEST")

if [[ -z "$ROW" ]]; then
    echo "No manifest row with index $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi

IFS=, read -r INDEX OBJECTIVE ARCHITECTURE CONDITION \
    ENCODING ABLATION SEED RESTART OUTPUT <<< "$ROW"

echo "task       $INDEX"
echo "objective  $OBJECTIVE"
echo "model      $ARCHITECTURE"
echo "condition  $CONDITION"
echo "encoding   $ENCODING"
echo "ablation   $ABLATION"
echo "seed       $SEED  restart $RESTART"
echo "output     $OUTPUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

if [[ -f "$OUTPUT/results.json" ]]; then
    echo "Already complete, nothing to do."
    exit 0
fi

if [[ -d "$OUTPUT" ]]; then
    echo "Removing incomplete output directory."
    rm -rf "$OUTPUT"
fi

python -u scripts/v6/train_v6.py \
    --architecture "$ARCHITECTURE" \
    --condition "$CONDITION" \
    --drug-encoding "$ENCODING" \
    --ablation "$ABLATION" \
    --seed "$SEED" \
    --restart "$RESTART" \
    --epochs 30 \
    --negatives 16 \
    --out "$OUTPUT"

echo
echo "task $INDEX complete."
