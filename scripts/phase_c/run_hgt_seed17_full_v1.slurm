#!/bin/bash
#SBATCH --job-name=pgx_hgt_s17
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/hgt_s17_%j.out
#SBATCH --error=logs/hgt_s17_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

: "${CONDITION:?CONDITION must be specified}"

echo "=== HGT SEED 17 ==="
echo "Condition: ${CONDITION}"
echo "Start: $(date)"

python scripts/phase_c/train_hgt_v1.py \
    --seed 17 \
    --condition "${CONDITION}" \
    --epochs 30 \
    --negatives 16 \
    --tag full30

echo "End: $(date)"
echo "SUCCESS: ${CONDITION} completed."
