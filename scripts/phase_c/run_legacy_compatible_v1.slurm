#!/bin/bash
#SBATCH --job-name=pgx_mlp_repro
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mlp_repro_%j.out
#SBATCH --error=logs/mlp_repro_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

python scripts/phase_c/train_molecular_legacy_compatible_v1.py
