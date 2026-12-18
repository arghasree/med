#!/bin/bash
#SBATCH --job-name=auc_ceiling
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/arghasre/olson/logs/auc_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/auc_%j.err

# The AUC test: linear vs nonlinear ceiling on preterm vs term.
#
# Cost is the nested MLP selection: per outer fold, 5 alphas x 5 inner folds x
# 5 init seeds = 125 small fits. 11 partitions x 5 folds = 55 outer folds, run 8
# at a time. Expect ~10 min for CV plus ~1-2 min for the 200-shuffle null. CPU on
# purpose - an 8x2 network on 108 rows never reaches a GPU's floor.

set -euo pipefail
module --force purge
module load StdEnv/2023 python/3.11.5
# same environment as run_knn.sh - auc_ceiling.py needs nothing knn_router.py
# does not (numpy, pandas, scikit-learn, joblib)
source /home/arghasre/scratch/BGD_venv/bin/activate
cd /scratch/arghasre/olson
mkdir -p logs

# one thread per joblib worker, otherwise 8 workers x 8 BLAS threads fight
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# main partition = the 5 folds every other result was scored on
python auc_ceiling.py --out results/auc \
    --folds-from results/weighted/config.json \
    --modes nested fixed --n-inner 5 \
    --repeats 10 --n-perm 200 \
    --mlp-seeds 0 1 2 3 4 \
    --n-jobs "${SLURM_CPUS_PER_TASK}"
