#!/bin/bash
#SBATCH --job-name=vae_router_heads
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/vae_router_heads_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/vae_router_heads_%j.err

# Three heads on the frozen mlp_8x2 trunk: head 0 = the base readout (now
# trainable), heads 1, 2 trained on the rows the base gets wrong, all three
# by WTA on those rows (head 0 also fits the rows the base gets right).
# Router: a small VAE fit on the PRETERM training rows only, with a
# preterm(0) / term(1) classifier on top; VAE-preterm -> head 0, VAE-term ->
# head 1 or 2 at random. Same 5 folds as every other run.
#
#   1. the requested setting: base on the class-balanced loss (preterm rows
#      weigh n_term / n_preterm), as results/base_head_router
#   2. the same with the routing flipped, as a check on the direction of
#      the rule (VAE-term -> head 0, VAE-preterm -> heads 1/2)
#
# NOT SUBMITTED. Then: sbatch run_vae_router_heads.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

COMMON="--folds-from results/auc/config.json --base-loss balanced --device cuda"

python vae_router_heads.py $COMMON --out results/vae_router_heads
python vae_router_heads.py $COMMON --flip-routing \
    --out results/vae_router_heads_flip

# the weighted-loss base of run_base_head_router.sh:
# python vae_router_heads.py --folds-from results/auc/config.json \
#     --base-loss weighted --base-omega 1.5 --base-ratio 1.5 \
#     --base-softness 7 --device cuda --out results/vae_router_heads_w1.5_r1.5
# the plain-MAE base (comparable with results/base_head_router_mae):
# python vae_router_heads.py --folds-from results/auc/config.json \
#     --base-loss mae --device cuda --out results/vae_router_heads_mae
# head 0 only in the WTA competition (no easy-row term):
# python vae_router_heads.py $COMMON --head0-rows hard \
#     --out results/vae_router_heads_h0hard

for d in results/vae_router_heads results/vae_router_heads_flip; do
    python plots_vae_router_heads.py --dir "$d" --theme light
done
