#!/bin/bash
#SBATCH --job-name=HomogGNN_V2
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --array=0-29%4
#SBATCH --output=logs/homog_gnn_v2_%A_%a.out
#SBATCH --error=logs/homog_gnn_v2_%A_%a.err

set -euo pipefail

cd ~/PGX_KG_V2
source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate

ARCHITECTURES=(gcn sage)
SEEDS=(17 29 43 71 101)
CONDITIONS=(heterogeneous no_edges string_only)

N_SEEDS=${#SEEDS[@]}
N_CONDITIONS=${#CONDITIONS[@]}
INDEX=${SLURM_ARRAY_TASK_ID}

COND_INDEX=$(( INDEX % N_CONDITIONS ))
SEED_INDEX=$(( (INDEX / N_CONDITIONS) % N_SEEDS ))
ARCH_INDEX=$(( INDEX / (N_CONDITIONS * N_SEEDS) ))

ARCHITECTURE=${ARCHITECTURES[$ARCH_INDEX]}
SEED=${SEEDS[$SEED_INDEX]}
CONDITION=${CONDITIONS[$COND_INDEX]}

echo "Task ${INDEX}: ${ARCHITECTURE} seed ${SEED} ${CONDITION}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u scripts/phase_c/train_homogeneous_gnn_v2.py \
    --architecture "${ARCHITECTURE}" \
    --condition "${CONDITION}" \
    --seed "${SEED}" \
    --epochs 30 \
    --negatives 16 \
    --tag full30

echo "Task ${INDEX} complete."
