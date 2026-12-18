#!/bin/bash
#SBATCH --job-name=fold_distribution
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/arghasre/olson/logs/fold_distribution_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/fold_distribution_%j.err

# Hold-out (processed_with_val/splits/test.npz) vs the 55 CV training sets in
# results/auc/config.json, training sets vs each other, and shift vs hold-out
# performance.  Cost is the classifier two-sample test: 56 sets x 201 label
# shuffles x 15 logreg fits, ~170k tiny fits, run 8 at a time - a few minutes.
# CPU only.  Also writes figures/pca_folds.png (PCA of the features, no model;
# adds well under a second).

set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2025a
source /home/arghasre/scratch/BGD_venv/bin/activate
cd /scratch/arghasre/olson
mkdir -p logs results/fold_distribution

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python fold_distribution.py \
    --holdout processed_with_val/splits/test.npz \
    --folds-from results/auc/config.json \
    --out results/fold_distribution \
    --n-null 1000 --n-perm 200 --c2st-reps 3 \
    --n-jobs "${SLURM_CPUS_PER_TASK}"
