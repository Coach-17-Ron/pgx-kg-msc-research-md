#!/bin/bash
#SBATCH --job-name=pgx_source_ablation
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-11%2
#SBATCH --output=logs/rgcn_src_%A_%a.out
#SBATCH --error=logs/rgcn_src_%A_%a.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2

seeds=(29 43 71 101)
sources=(STRING Reactome ClinPGx)

seed_index=$((SLURM_ARRAY_TASK_ID / 3))
source_index=$((SLURM_ARRAY_TASK_ID % 3))

seed="${seeds[$seed_index]}"
source_name="${sources[$source_index]}"

output="artifacts/phase_c/rgcn_source_ablation_v1/without_${source_name}/seed_${seed}/heterogeneous/full30/results.json"

if [[ -f "$output" ]]; then
    echo "Existing result found: $output"
    echo "Skipping to avoid overwriting."
    exit 0
fi

echo "=================================="
echo "RGCN SOURCE ABLATION"
echo "Seed: $seed"
echo "Removed source: $source_name"
echo "Started: $(date)"
echo "=================================="

python scripts/phase_c/train_rgcn_source_ablation_v1.py \
    --seed "$seed" \
    --condition heterogeneous \
    --drop-source "$source_name" \
    --epochs 30 \
    --negatives 16 \
    --tag full30

echo "SUCCESS: seed=$seed without_$source_name"
