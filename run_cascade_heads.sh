#!/bin/bash
#SBATCH --job-name=cascade_heads
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/cascade_heads_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/cascade_heads_%j.err

# Cascading last-layer heads on the frozen mlp_8x2 trunk, with the capped
# disagreement term (lambda = 0.5) and the lambda = 0 ablation (plain cascade),
# on the same 5 folds as run_disagree.sh. Per-head SHAP on the test rows in
# both runs. Each run is a few dozen seconds of training plus the SHAP pass.
#
# NOT SUBMITTED. Then: sbatch run_cascade_heads.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

COMMON="--folds-from results/auc/config.json --heads 4 --pool nested --disagree-cap 30 --head-epochs 500 --shap"

# ---- the cascade with the disagreement term
python cascade_heads.py $COMMON --disagree 0.5 --out results/cascade_heads

# ---- ablation: lambda = 0, a plain cascade. If the numbers survive this,
#      the disagreement term is not what produced them.
python cascade_heads.py $COMMON --disagree 0 --out results/cascade_heads_lambda0

python plots_cascade_heads.py --dir results/cascade_heads \
    --ablation results/cascade_heads_lambda0 --theme both
python plots_cascade_heads.py --dir results/cascade_heads_lambda0 \
    --ablation results/cascade_heads --theme both
