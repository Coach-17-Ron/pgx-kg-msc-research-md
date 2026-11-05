#!/bin/bash
#SBATCH --job-name=pgx_rgcn_5seed
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/rgcn_5seed_%j.out
#SBATCH --error=logs/rgcn_5seed_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

for seed in 29 43 71 101; do
    for condition in no_edges heterogeneous; do
        echo ""
        echo "===================================="
        echo "SEED: $seed"
        echo "CONDITION: $condition"
        echo "===================================="

        python scripts/phase_c/train_rgcn_v1.py \
            --seed "$seed" \
            --condition "$condition" \
            --epochs 30 \
            --negatives 16 \
            --tag full30
    done
done

echo "SUCCESS: All remaining RGCN experiments completed."
