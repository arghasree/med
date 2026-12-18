#!/bin/bash
#SBATCH --job-name=pca_latent
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/pca_latent_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/pca_latent_%j.err

# PCA of the penultimate-layer latent space, one panel per weighted-loss cell.
#
# cv_weighted.py saved predictions but no checkpoints, so every cell has to be
# refit to get a network to hook. Same CPU-only reasoning as run_weighted.sh:
# batch 16 on a 23-feature MLP is launch-latency bound on a GPU, so no --gres.
#
#   --fit fold --folds all   40 cells x 5 folds = 200 refits   (~ the same wall
#                            clock as the sweep itself, a few minutes)
#   --fit full               40 refits
#
# Rerunning the figures alone costs nothing: --from-cache reads
# results/weighted/latent/*.npz and fits no network at all.
#
# Smoke test first - one cell, one fold, one refit, a few seconds:
#   python pca_latent.py --dir results/weighted --fit fold --folds 0 \
#       --cells om1_R1_s3_neutral om1.5_R1.5_s7 --ncols 2
# It prints "refit vs stored preds: worst |diff|" - that number must be ~1e-12.
#
# NOT SUBMITTED. Set the env lines below, then: sbatch run_pca_latent.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

# The env needs torch + pandas + scikit-learn + matplotlib, i.e. whatever ran
# cv_weighted.py. Verify with `module spider python` before loading.
# module load StdEnv/2023 python/3.11.5
# source /scratch/arghasre/<venv>/bin/activate

# the five CV models per cell, out-of-sample rows, one figure per fold
python pca_latent.py --dir results/weighted --fit fold --folds all

# one model per cell on all 135 rows: single basis, easiest to read side by side
python pca_latent.py --dir results/weighted --fit full

# same latents, coloured by gestational age instead of the preterm split
python pca_latent.py --dir results/weighted --fit full --color ga --from-cache \
    --out results/weighted/figures/ga_coloured
