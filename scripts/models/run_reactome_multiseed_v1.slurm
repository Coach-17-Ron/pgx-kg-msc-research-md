#!/bin/bash
#SBATCH --job-name=pgx_reactome
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/reactome_%j.out
#SBATCH --error=logs/reactome_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1

for seed in 17 29 43 71 101; do
    for condition in reactome no_pathway; do
        echo ""
        echo "================================"
        echo "SEED: $seed"
        echo "CONDITION: $condition"
        echo "================================"

        python \
          scripts/models/generated_reactome_multiseed_v1/${condition}_seed${seed}.py
    done
done

echo "SUCCESS: All 10 Reactome runs completed."
