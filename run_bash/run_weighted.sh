#!/bin/bash
#SBATCH --job-name=wloss_grid
#SBATCH --account=CHANGE_ME              # set your account before submitting
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/wloss_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/wloss_%j.err

# Weighted-loss grid search: mlp_8x2, 1 seed, 5 folds, 40 cells = 200 fits.
# CPU on purpose -- batch 16 on a 23-feature MLP is launch-latency bound on a
# GPU, same reason cv_mlp.py defaults to --device cpu. No --gres requested.
#
# NOT SUBMITTED. Set --account, then: sbatch run_weighted.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

# module load python/<ver>   <- verify with `module spider python` first
# source /scratch/arghasre/<venv>/bin/activate

python preterm_loss.py                  # self-checks: the reductions must hold

python cv_weighted.py \
    --out results/weighted \
    --width 8 --depth 2 \
    --seed 0 --n-folds 5 \
    --omegas 1 1.5 2 3 \
    --ratios 1 1.5 2 3 \
    --softness 3 7 14

python plots_weighted.py --dir results/weighted
