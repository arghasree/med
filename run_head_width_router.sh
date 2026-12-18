#!/bin/bash
#SBATCH --job-name=hw_router
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/arghasre/olson/logs/hw_router_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/hw_router_%j.err

# Version 2: the pairwise binary router (binary_router.py) -- sequential
# tournament and round robin -- on the frozen mlp_8x2 trunk and frozen WTA
# heads, same 5 folds and settings as run_binary_router.sh (T = 5 d, all four
# variants A-D). The ablation is the heads: every head gets an extra ReLU
# layer of width
#   H = 4 8 16 32 64        (--head-hidden; 0 = the affine heads of binary_router)
# residual on the affine anchor, u_k = 0 at init (see disagree_heads.Heads).
# The heads are fitted WTA on the hard rows as before, then frozen; the router
# never moves them. H = 0 is re-run so the affine reference is on the plot.
# ~100 s per run at H = 0.
#
# NOT SUBMITTED. Then: sbatch run_head_width_router.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

COMMON="--folds-from results/auc/config.json --width 8 --depth 2 --heads 4 --temperature 5 --device cuda"

DIRS=()
for H in 0 4 8 16 32 64; do
    OUT=results/head_width/router_h$H
    python binary_router.py $COMMON --head-hidden $H --out $OUT
    DIRS+=("$OUT")
done

python plots_head_width.py --kind router --dirs "${DIRS[@]}" \
    --out results/head_width/figures --theme light
