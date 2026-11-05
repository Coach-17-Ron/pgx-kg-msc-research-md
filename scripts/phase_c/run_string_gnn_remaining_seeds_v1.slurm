#!/bin/bash
#SBATCH --job-name=pgx_gnn_5seed
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gnn_5seed_%j.out
#SBATCH --error=logs/gnn_5seed_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

for seed in 29 43 71 101; do
    for architecture in gcn sage; do
        for condition in no_neighbour string; do
            echo ""
            echo "===================================="
            echo "SEED: $seed"
            echo "ARCHITECTURE: $architecture"
            echo "CONDITION: $condition"
            echo "===================================="

            python scripts/phase_c/train_string_gnn_v1.py \
                --seed "$seed" \
                --architecture "$architecture" \
                --condition "$condition" \
                --epochs 30 \
                --negatives 16 \
                --output-tag full30
        done
    done
done

echo "SUCCESS: All remaining GNN experiments completed."
