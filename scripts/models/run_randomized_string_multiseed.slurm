#!/bin/bash
#SBATCH --job-name=pgx_random_string
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/random_string_%j.out
#SBATCH --error=logs/random_string_%j.err

set -euo pipefail

source ~/MLPKGA007_MSC_clean/.venv-pyg-p100/bin/activate
cd ~/PGX_KG_V2

export PYTHONUNBUFFERED=1

for seed in 17 29 43 71 101; do
    for repeat in 1 2 3; do
        echo ""
        echo "================================"
        echo "SEED: $seed"
        echo "REPEAT: $repeat"
        echo "================================"

        python \
          scripts/models/generated_randomized_string_v1/random_seed${seed}_repeat${repeat}.py
    done
done

echo "SUCCESS: All 15 randomized runs completed."
