#!/bin/bash
#SBATCH --job-name=contrastive_full
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=16
#SBATCH --gpus=l40s:1
#SBATCH --mem=40G
#SBATCH --time=8:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/contrastive_full_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/contrastive_full_%j.err

# The full contrastive experiment: D0-D3, augment on and off, 5 seeds,
# 11 partitions x 5 outer folds, nested 3-fold inner selection.
#
# Cost, counted rather than guessed. Every grid point is fitted on each of the
# 3 inner splits; the CHOSEN one is refitted once per fold. So the count is
# (configs x 3 inner x encoders) + encoders, per design per seed:
#     D0        no encoder                              =   0
#     D1_aug   18 x 3 x 1 + 1 =  55    D1_noaug  6 x 3 + 1 =  19
#     D2_aug   55                      D2_noaug          =  19
#     D3_aug   18 x 3 x 3 + 3 = 165    D3_noaug 6 x 3 x 3 + 3 = 57
#   = 370 per seed, x 5 seeds x 55 folds = ~102k encoder fits.
# (The smoke test watched exactly 165 on one D3_aug fold, which is where this
# formula comes from.)
# Each is <= 300 full-batch steps on <= 108 rows. The expensive ones are the
# RnC fits with augmentation, whose loss builds an (M, M, M) mask at M = 216.
# 55 outer folds run in parallel, so wall time is roughly (total CPU time)/16.
# The script prints its own fit count before it starts.
#
# NOT SUBMITTED. Run run_contrastive_smoke.sh first and read it.
# Submit with: sbatch run_contrastive_full.sh

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate


cd /scratch/arghasre/olson
mkdir -p logs results/contrastive

# One thread per joblib worker, or 16 workers x 16 BLAS/torch threads fight.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -m contrastive.run_full \
    --out results/contrastive \
    --folds-from results/auc/config.json \
    --augment both \
    --designs D0 D1 D2 D3 \
    --seeds 0 1 2 3 4 \
    --n-inner 3 \
    --n-jobs "${SLURM_CPUS_PER_TASK}"

# Figures. Reads the CSVs above and refits nothing, so it is safe to rerun on
# its own: python -m contrastive.plots --dir results/contrastive
python -m contrastive.plots --dir results/contrastive --theme light
