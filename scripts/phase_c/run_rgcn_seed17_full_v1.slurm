#!/bin/bash
#SBATCH --job-name=pgx_rgcn_s17
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/rgcn_seed17_%j.out
#SBATCH --error=logs/rgcn_seed17_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

for condition in no_edges heterogeneous; do
    echo ""
    echo "===================================="
    echo "SEED: 17"
    echo "CONDITION: $condition"
    echo "===================================="

    python scripts/phase_c/train_rgcn_v1.py \
        --seed 17 \
        --condition "$condition" \
        --epochs 30 \
        --negatives 16 \
        --tag full30
done

echo "SUCCESS: Both RGCN experiments completed."
