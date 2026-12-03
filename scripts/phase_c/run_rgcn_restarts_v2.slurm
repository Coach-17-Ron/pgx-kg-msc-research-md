#!/bin/bash
#SBATCH --job-name=RGCN_Restarts_V2
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --array=0-149%8
#SBATCH --output=logs/rgcn_restarts_v2_%A_%a.out
#SBATCH --error=logs/rgcn_restarts_v2_%A_%a.err

set -euo pipefail

cd ~/PGX_KG_V2
source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate

SEEDS=(17 29 43 71 101)
RESTARTS=(0 1 2 3 4)
CONDITIONS=(full no_edges ClinPGx STRING Reactome SSI_DDI)

N_RESTARTS=${#RESTARTS[@]}
N_CONDITIONS=${#CONDITIONS[@]}
INDEX=${SLURM_ARRAY_TASK_ID}

COND_INDEX=$(( INDEX % N_CONDITIONS ))
RESTART_INDEX=$(( (INDEX / N_CONDITIONS) % N_RESTARTS ))
SEED_INDEX=$(( INDEX / (N_CONDITIONS * N_RESTARTS) ))

SEED=${SEEDS[$SEED_INDEX]}
RESTART=${RESTARTS[$RESTART_INDEX]}
CONDITION=${CONDITIONS[$COND_INDEX]}

echo "Task ${INDEX}: seed ${SEED} restart ${RESTART} ${CONDITION}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "${CONDITION}" in
  full)
    python -u scripts/phase_c/train_rgcn_v2.py \
        --condition heterogeneous --seed "${SEED}" \
        --restart "${RESTART}" --epochs 30 --negatives 16 --tag full30
    ;;
  no_edges)
    python -u scripts/phase_c/train_rgcn_v2.py \
        --condition no_edges --seed "${SEED}" \
        --restart "${RESTART}" --epochs 30 --negatives 16 --tag full30
    ;;
  *)
    python -u scripts/phase_c/train_rgcn_v2.py \
        --condition heterogeneous --drop-source "${CONDITION}" \
        --seed "${SEED}" --restart "${RESTART}" \
        --epochs 30 --negatives 16 --tag full30
    ;;
esac

echo "Task ${INDEX} complete."
