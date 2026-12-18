#!/bin/bash
#SBATCH --job-name=disagree
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/arghasre/olson/logs/disagree_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/disagree_%j.err

# Disagreeing last-layer heads on the rows an mlp_8x2 misclassifies, in both
# variants (frozen trunk, trainable trunk) plus the two ablations that decide
# whether the result means anything.
#
# 5 base fits per variant plus K head fits over at most a few dozen rows each.
#
# GPU: a quarter of an L40S. The model is an 8x2 MLP over 135 rows and 23
# features, so this is nowhere near a whole card -- the fractional GRES is what
# keeps the other three slices available to the queue. Change to
# --gres=gpu:l40s:1 if a full card is wanted.
#
# NOT SUBMITTED. Then: sbatch run_disagree.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

FOLDS="--folds-from results/auc/config.json"   # the same 5 folds the AUC run scored
COMMON="--heads 4 --disagree 0.5 --disagree-cap 30 --head-epochs 500 $FOLDS --shap"   # --shap: per-head SHAP on the test rows

# ---- variant A: trunk frozen, only the head deltas move
python disagree_heads.py $COMMON --trunk frozen --out results/disagree_frozen

# ---- variant B: trunk trainable as well (w0/b0 still frozen in both)
python disagree_heads.py $COMMON --trunk trainable --out results/disagree_trunk

# ---- ablation 1: no disagreement term. If the headline numbers survive this,
#      the disagreement hypothesis is not what produced them.
python disagree_heads.py $COMMON --disagree 0 --trunk frozen \
    --out results/disagree_lambda0

# ---- ablation 2: bias frozen, so a head can only differ by a weight change.
#      This is the direct test that the heads are not just bias shifts.
python disagree_heads.py $COMMON --delta weight --trunk frozen \
    --out results/disagree_weightonly

for d in results/disagree_frozen results/disagree_trunk \
         results/disagree_lambda0 results/disagree_weightonly; do
    python plots_disagree.py --dir "$d" --theme both
    python plots_disagree_shap.py --dir "$d" --theme both --router centroid
done
