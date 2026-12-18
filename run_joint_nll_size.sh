#!/bin/bash
#SBATCH --job-name=joint_nll_size
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/arghasre/olson/logs/joint_nll_size_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/joint_nll_size_%j.err

# Model-size ablation for joint_heads.py --mix nll (the mixture NLL
# -log sum w exp(-|p-y|/s), s = 7 d), same 5 folds and settings as
# run_joint_heads.sh / run_joint_wta_all.sh. Only the base trunk changes:
#   width  4 8 16 32 64
#   depth  1 2 3 4         (depth x (Linear, ReLU, Dropout), then the readout)
# 20 runs; 8x2 is the existing results/joint_nll setting and is re-run here so
# the grid is self-contained. Each run is ~45 s at 8x2, so the whole grid
# should take well under the 1.5 h limit.
# gate_only / joint_warm / joint_cold are fitted in every fold as before.
#
# NOT SUBMITTED. Then: sbatch run_joint_nll_size.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

COMMON="--folds-from results/auc/config.json --heads 4 --gate-input x --balance 0.1 --mix-epochs 500 --mix nll"

DIRS=()
for D in 1 2 3 4; do
    for W in 4 8 16 32 64; do
        OUT=results/joint_nll_size/w${W}_d${D}
        python joint_heads.py $COMMON --width $W --depth $D --out $OUT
        DIRS+=("$OUT")
    done
done

# MAE vs width, one line per depth, one panel per system
python plots_joint_heads.py --dirs "${DIRS[@]}" --only model_size \
    --out results/joint_nll_size/figures --theme light
# full figure set for the default-size run, for reference against joint_nll
python plots_joint_heads.py --dirs results/joint_nll_size/w8_d2 --theme light
