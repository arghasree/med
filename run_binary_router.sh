#!/bin/bash
#SBATCH --job-name=binary_router
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/arghasre/olson/logs/binary_router_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/binary_router_%j.err

# Pairwise binary router (binary_router.tex) on the frozen mlp_8x2 trunk and
# the disagree_heads.py WTA heads, same 5 folds as joint_heads.py.
#   A hard/no-emb   B hard/emb   C soft/no-emb   D soft/emb (proposed)
# Main run: all four variants at T = 5 d. Then a temperature sweep of the
# soft variants only (A and B do not use T). On one L40S; binary_router.py
# falls back to CPU (with a warning) if torch sees no GPU.
#
# NOT SUBMITTED. Then: sbatch run_binary_router.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

COMMON="--folds-from results/auc/config.json --heads 4 --device cuda"

python binary_router.py $COMMON --temperature 5 --out results/binary_router

for T in 1 2 10 20; do
    python binary_router.py $COMMON --variants C D --temperature $T \
        --out results/binary_router_T$T
done

# every figure for the main run, light 
python plots_binary_router.py --dirs results/binary_router --theme light
# the soft-target temperature sweep (T = 1, 2, 5, 10, 20)
python plots_binary_router.py --dirs results/binary_router \
    results/binary_router_T1 results/binary_router_T2 \
    results/binary_router_T10 results/binary_router_T20 \
    --only temperature --out results/binary_router/figures_temperature \
    --theme light
