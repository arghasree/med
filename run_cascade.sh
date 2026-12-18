#!/bin/bash
#SBATCH --job-name=cascade
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/cascade_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/cascade_%j.err

# Cascading last-layer heads on a frozen mlp_8x2 backbone, omega = 1.5, R = 1.5.
#
# 5 base fits (one per fold) plus a handful of head fits per fold. The heads are
# affine readouts of a cached 8-d latent over at most a few dozen rows, so they
# cost nothing next to the base fits. CPU on purpose, same as run_weighted.sh.
#
# NOT SUBMITTED. Set the env lines, then: sbatch run_cascade.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

# needs torch + pandas + scikit-learn + matplotlib, i.e. the env that ran
# cv_weighted.py. Verify with `module spider python` first.
# module load StdEnv/2023 python/3.11.5
# source /scratch/arghasre/<venv>/bin/activate

python cascade_last_layer.py --out results/cascade \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --distance nn --radius-pct 95 \
    --folds-from results/weighted/config.json

# how much the answer moves with the trust-region width
for P in 90 95; do
  python cascade_last_layer.py --out results/cascade_p$P \
      --omega 1.5 --ratio 1.5 --softness 7 --radius-pct $P \
      --folds-from results/weighted/config.json
done

# the cascade-specific figures: stage funnel, trust regions, router choice,
# and the domains drawn in the latent plane. Reads the CSVs, refits nothing.
python plots_cascade.py --dir results/cascade

# and the picture w8 draws, base against the routed cascade
python plot_w8_cell.py --dir results/cascade --cells base routed \
    --no-neutral --name cascade_pred_vs_true

# does a head do more than the constant shift a bias delta buys for free?
python cascade_last_layer.py --out results/cascade_wonly \
    --omega 1.5 --ratio 1.5 --softness 7 --delta weight \
    --folds-from results/weighted/config.json
