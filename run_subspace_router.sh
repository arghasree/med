#!/bin/bash
#SBATCH --job-name=subspace_router
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/subspace_router_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/subspace_router_%j.err

# Class-balanced mlp_8x2 base -> 3 heads (the base readout, now TRAINABLE, +
# 2 new heads) fit by WTA on the base's misclassified training rows of the
# frozen trunk -> a router of 3 logistic regressions, each on a random subset
# of m input features, sending each row to the MODE of their picks. m is
# tuned per fold by 5-fold CV over the train + inner-val rows (never the test
# fold) over m in {1 2 3 4 6 8 12 16 23}, 10 subset draws per m. Same 5 folds
# as every other run. On one L40S: the base fit and the WTA heads run on
# the GPU (torch); the router members are sklearn and run on the CPUs.
#
# NOT SUBMITTED. Then: sbatch run_subspace_router.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

COMMON="--folds-from results/auc/config.json --base-loss balanced --heads 2 --n-models 3 --device cuda"

python subspace_router.py $COMMON --out results/subspace_router

# Ablations (uncomment to run):
# head 0 kept on the rows the base already gets right (anchor lambda = 1):
# python subspace_router.py $COMMON --head0-anchor 1 \
#     --out results/subspace_router_anchor1
# head 0 frozen, as in base_head_router.py -- isolates what training the
# base's last layer buys:
# python subspace_router.py $COMMON --head0 frozen \
#     --out results/subspace_router_head0frozen
# shallow trees instead of logistic regression as router members:
# python subspace_router.py $COMMON --router-model tree --tree-depth 3 \
#     --out results/subspace_router_tree

python plots_subspace_router.py --dir results/subspace_router --theme light
