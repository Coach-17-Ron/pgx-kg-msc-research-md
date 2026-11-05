#!/bin/bash
#SBATCH --job-name=pgx_rgat_remaining
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-7%2
#SBATCH --output=logs/rgat_remaining_%A_%a.out
#SBATCH --error=logs/rgat_remaining_%A_%a.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

seeds=(29 43 71 101)
conditions=(no_edges heterogeneous)

seed_index=$((SLURM_ARRAY_TASK_ID / 2))
condition_index=$((SLURM_ARRAY_TASK_ID % 2))

seed="${seeds[$seed_index]}"
condition="${conditions[$condition_index]}"

echo "Seed: $seed"
echo "Condition: $condition"
echo "Start: $(date)"

python scripts/phase_c/train_rgat_blocks8_v1.py \
  --seed "$seed" \
  --condition "$condition" \
  --epochs 30 \
  --negatives 16 \
  --tag full30

echo "End: $(date)"
echo "SUCCESS: seed=$seed condition=$condition"
