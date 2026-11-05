#!/bin/bash
#SBATCH --job-name=pgx_mlp_5seed
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/mlp_5seed_%j.out
#SBATCH --error=logs/mlp_5seed_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

for seed in 29 43 71 101; do
    echo "=================================="
    echo "SEED: $seed"
    echo "=================================="

    python \
      scripts/phase_c/train_molecular_legacy_seed${seed}_v1.py
done

echo "SUCCESS: Remaining four molecular baseline runs completed."
