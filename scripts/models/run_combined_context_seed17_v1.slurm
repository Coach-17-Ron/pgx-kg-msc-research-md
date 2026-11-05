#!/bin/bash
#SBATCH --job-name=pgx_combined_context
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/combined_context_%j.out
#SBATCH --error=logs/combined_context_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1

for condition in neither string_only reactome_only combined; do
    echo ""
    echo "================================"
    echo "CONDITION: $condition"
    echo "================================"

    python \
      scripts/models/combined_context_seed17_v1/${condition}.py
done

echo "SUCCESS: Four combined-context experiments completed."
