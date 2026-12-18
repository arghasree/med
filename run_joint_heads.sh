#!/bin/bash
#SBATCH --job-name=joint_heads
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/joint_heads_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/joint_heads_%j.err

# Jointly trained gate + last-layer heads (mixture of experts) on the frozen
# mlp_8x2 trunk, against the post-hoc logistic routers of disagree_heads.py,
# on the same 5 folds. Three mixing rules:
#   output    |sum w p - y|          cooperative ("w1 h1 + w2 h2 + ...")
#   expected  sum w |p - y|          competitive
#   nll       -log sum w e^{-|e|/s}  competitive, Jacobs et al. mixture
# Each run fits gate_only / joint_warm / joint_cold in every fold. No SHAP,
# so each run is a minute or two.
#
# NOT SUBMITTED. Then: sbatch run_joint_heads.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

COMMON="--folds-from results/auc/config.json --heads 4 --gate-input x --balance 0.1 --mix-epochs 500"

for MIX in output expected nll; do
    python joint_heads.py $COMMON --mix $MIX --out results/joint_$MIX
done

python plots_joint_heads.py --dirs results/joint_output results/joint_expected \
    results/joint_nll --theme both
python plots_joint_heads.py --dirs results/joint_expected --theme both
python plots_joint_heads.py --dirs results/joint_nll --theme both
