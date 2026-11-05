#!/bin/bash
#SBATCH --job-name=pgx_mlp_matched
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/mlp_matched_%j.out
#SBATCH --error=logs/mlp_matched_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

for seed in 17 29 43 71 101; do
    echo ""
    echo "================================"
    echo "MATCHED MOLECULAR BASELINE"
    echo "SEED: $seed"
    echo "================================"

    python \
      scripts/phase_c/molecular_matched_v1/train_seed${seed}.py
done

echo "SUCCESS: All five matched MLP runs completed."
