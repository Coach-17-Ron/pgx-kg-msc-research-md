#!/bin/bash
#SBATCH --job-name=FinalTestEval_V2
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/final_test_eval_v2_%j.out
#SBATCH --error=logs/final_test_eval_v2_%j.err

set -euo pipefail

cd ~/PGX_KG_V2
source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate

echo "=== Final held-out test evaluation, version 2 ==="
echo "Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Inference only: eight models x five seeds. The six primary models all
# read the same 22-relation heterogeneous graph; the two STRING-only
# runs are evaluated separately as graph-scope comparators.
python -u scripts/phase_c/final_test_evaluation_v2.py

echo "=== done ==="
ls -la artifacts/phase_c/final_test_evaluation_v2/
