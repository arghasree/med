#!/bin/bash
#SBATCH --job-name=joint_wta_all
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus=1
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/joint_wta_all_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/joint_wta_all_%j.err

# joint_heads.py with the gate taken out of the head loss, same 5 folds and
# settings as run_joint_heads.sh:
#   wta   heads trained winner-take-all on every training row (eps 0.05),
#         no disagreement term
#   all   every row to every head equally, diversity from the capped
#         disagreement bonus only (lambda 0.5, cap 30 d -- the values the WTA
#         pre-training uses)
# In both the gate is trained on the mixture NLL -log sum w exp(-|p-y|/s),
# s = 7 d (--laplace-scale), with the head predictions detached.
# gate_only / joint_warm / joint_cold are fitted in every fold as before.
#
# NOT SUBMITTED. Then: sbatch run_joint_wta_all.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

COMMON="--folds-from results/auc/config.json --heads 4 --gate-input x --balance 0.1 --mix-epochs 500"

python joint_heads.py $COMMON --mix wta --joint-disagree 0.0 --out results/joint_wta
python joint_heads.py $COMMON --mix all --joint-disagree 0.5 --out results/joint_all

python plots_joint_heads.py --dirs results/joint_wta --theme both
python plots_joint_heads.py --dirs results/joint_all --theme both
# all five mixing rules side by side (the first three from run_joint_heads.sh)
python plots_joint_heads.py --dirs results/joint_wta results/joint_all \
    results/joint_output results/joint_expected results/joint_nll \
    --only mix_compare --out results/joint_wta/figures_compare --theme light
