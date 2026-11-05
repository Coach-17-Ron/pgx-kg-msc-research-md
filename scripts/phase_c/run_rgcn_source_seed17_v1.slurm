#!/bin/bash
#SBATCH --job-name=pgx_rgcn_sources
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%2
#SBATCH --output=logs/rgcn_sources_%A_%a.out
#SBATCH --error=logs/rgcn_sources_%A_%a.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

sources=(STRING Reactome ClinPGx)
source_name="${sources[$SLURM_ARRAY_TASK_ID]}"

echo "Seed: 17"
echo "Removed source: $source_name"
echo "Started: $(date)"

python scripts/phase_c/train_rgcn_source_ablation_v1.py \
    --seed 17 \
    --condition heterogeneous \
    --drop-source "$source_name" \
    --epochs 30 \
    --negatives 16 \
    --tag full30

echo "Completed: $(date)"
echo "SUCCESS: without_$source_name"
