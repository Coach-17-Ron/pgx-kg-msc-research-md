#!/bin/bash
#SBATCH --job-name=pgx_gnn_s17
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/gnn_seed17_%j.out
#SBATCH --error=logs/gnn_seed17_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

for architecture in gcn sage; do
    for condition in no_neighbour string; do

        echo ""
        echo "===================================="
        echo "ARCHITECTURE: $architecture"
        echo "CONDITION: $condition"
        echo "SEED: 17"
        echo "===================================="

        python scripts/phase_c/train_string_gnn_v1.py \
            --architecture "$architecture" \
            --condition "$condition" \
            --seed 17 \
            --epochs 30 \
            --negatives 16 \
            --output-tag full30
    done
done

echo "SUCCESS: All four GNN experiments completed."
