#!/bin/bash
#SBATCH --job-name=hw_joint
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/hw_joint_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/hw_joint_%j.err

# Version 1: gate + heads trained jointly (joint_heads.py, --mix nll), trunk
# fixed at mlp_8x2, same 5 folds and settings as run_joint_heads.sh. The
# ablation is the heads: every head gets an extra ReLU layer of width
#   H = 4 8 16 32 64        (--head-hidden; 0 = the affine heads of joint_nll)
# p_k(z) = z.(w0 + dw_k) + (b0 + db_k) + u_k . relu(A_k z + c_k), u_k = 0 at
# init, so every head still starts as the base readout. The WTA pre-training
# (warm start / gate_only / post-hoc router) uses the same head architecture.
# H = 0 is re-run so the affine reference sits on the same plot.
#
# NOT SUBMITTED. Then: sbatch run_head_width_joint.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

COMMON="--folds-from results/auc/config.json --width 8 --depth 2 --heads 4 --gate-input x --balance 0.1 --mix-epochs 500 --mix nll"

DIRS=()
for H in 0 4 8 16 32 64; do
    OUT=results/head_width/joint_h$H
    python joint_heads.py $COMMON --head-hidden $H --out $OUT
    DIRS+=("$OUT")
done

python plots_head_width.py --kind joint --dirs "${DIRS[@]}" \
    --out results/head_width/figures --theme light
