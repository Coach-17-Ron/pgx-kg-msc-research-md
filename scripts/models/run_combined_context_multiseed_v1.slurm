#!/bin/bash
#SBATCH --job-name=pgx_combined_5seed
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/combined_5seed_%j.out
#SBATCH --error=logs/combined_5seed_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1

for seed in 17 29 43 71 101; do
    for condition in neither string_only reactome_only combined; do
        echo ""
        echo "================================"
        echo "SEED: $seed"
        echo "CONDITION: $condition"
        echo "================================"

        python \
          scripts/models/combined_context_multiseed_v1/${condition}_seed${seed}.py
    done
done

echo "SUCCESS: All 20 combined-context runs completed."
