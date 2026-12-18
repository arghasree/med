#!/bin/bash
#SBATCH --job-name=contrastive_latent_pca
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/contrastive_latent_pca_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/contrastive_latent_pca_%j.err

# PCA of every contrastive embedding (and D0's raw features), coloured by
# preterm vs term. See contrastive/latent_pca.py for what is drawn and why.
#
# run_full saved no encoder weights, so each one is refitted at the settings its
# fold x seed selected (read from per_fold.csv). Refits only, no inner loop:
#     per seed per fold: D1 2 + D2 2 + D3 6 = 10 encoders
#     x 5 seeds x 55 folds = 2750 fits
# vs ~133k in the full run (183 min on 16 CPUs), so expect a few minutes.
# No GPU: 108-row full-batch fits are launch-latency bound, and the full run
# did them on CPU too.
#
# The log prints "refit vs stored run: router AUC worst |diff| ..." -- that must
# be ~0, or the pictures are of the same recipe but not the scored encoders.
#
# Smoke first if you like (one fold, one seed, seconds, fine inside salloc):
#   python -m contrastive.latent_pca --partitions main --max-folds 1 --seeds 0 \
#       --plot main:0 --out results/contrastive/latent_pca_smoke
#
# NOT SUBMITTED. Submit with: sbatch run_contrastive_latent_pca.sh

set -euo pipefail

# Same environment that produced results/contrastive (config.json: torch 2.13.0)
module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

cd /scratch/arghasre/olson
mkdir -p logs results/contrastive/latent_pca

# One thread per worker, as in run_contrastive_full.sh -- also what makes the
# refits bit-identical to the scored encoders.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# All 55 folds x 5 seeds for the separation summary; PCA panels for the five
# main-partition folds at seed 0.
python -m contrastive.latent_pca \
    --dir results/contrastive \
    --out results/contrastive/latent_pca \
    --plot main:0 main:1 main:2 main:3 main:4 \
    --plot-seed 0 \
    --n-jobs "${SLURM_CPUS_PER_TASK}"

# Redraw without refitting (e.g. dark theme, or other folds already cached):
#   python -m contrastive.latent_pca --from-cache --theme dark
