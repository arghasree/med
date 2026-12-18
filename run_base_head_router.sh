#!/bin/bash
#SBATCH --job-name=base_head_router
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/base_head_router_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/base_head_router_%j.err

# Head 0 = the original model's readout (frozen) + 4 WTA heads (lambda = 0,
# frozen trunk, as `disagree_heads.py --disagree 0 --trunk frozen`), routed by
# the pairwise binary router of run_binary_router.sh: sequential tournament
# and round robin, variants A-D at T = 5 d. Same 5 folds as every other run.
#
#   1. base trained on the weighted loss, the omega = 1.5, R = 1.5, s = 7 d
#      cell (cascade_last_layer.py's base)             <- the requested setting
#   2. base trained on plain MAE: the base model disagree_heads.py and
#      binary_router.py actually fit, so this one is comparable with
#      results/disagree_lambda0 and results/binary_router
#
# Only the base fit sees the weighted loss. Its readout is head 0: no
# parameters in the head stage, but one of the 5 heads the router is trained
# on and picks from at test time.
#
# NOT SUBMITTED. Then: sbatch run_base_head_router.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

COMMON="--folds-from results/auc/config.json --heads 4 --disagree 0 --temperature 5 --device cuda"

python base_head_router.py $COMMON --base-loss weighted \
    --base-omega 1.5 --base-ratio 1.5 --base-softness 7 \
    --out results/base_head_router_w1.5_r1.5
python base_head_router.py $COMMON --base-loss mae \
    --out results/base_head_router_mae

# the class-balanced base (preterm rows weigh n_term / n_preterm, R = 1):
# python base_head_router.py $COMMON --base-loss balanced \
#     --out results/base_head_router
# the heads trained on EVERY training row instead of the misclassified ones
# (head 0 then keeps the rows the base already fits):
# python base_head_router.py $COMMON --base-loss weighted --head-rows all \
#     --out results/base_head_router_w1.5_r1.5_allrows

for d in results/base_head_router_w1.5_r1.5 results/base_head_router_mae; do
    python plots_base_head_router.py --dir "$d" --theme light
done
