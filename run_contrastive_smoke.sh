#!/bin/bash
#SBATCH --job-name=contrastive_smoke
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/contrastive_smoke_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/contrastive_smoke_%j.err

# Smoke tests for the contrastive experiment: six alarms on ONE outer fold
# (main partition, fold 0) with one seed. Read the output before running the
# full experiment - run_full.sh deliberately does not depend on this job.
#
# Cost: a few dozen encoder fits on <= 108 rows. CPU on purpose; a 23->32->16
# network on 108 rows never reaches a GPU's floor.
#
# NOT SUBMITTED. Submit with: sbatch run_contrastive_smoke.sh

set -euo pipefail
module --force purge
module load StdEnv/2023 python/3.11.5 scipy-stack/2024a

# NOTE: scipy-stack/2024a supplies scipy, which the venv below does not have
# (sklearn imports it). 2024a is the release whose numpy is 1.26.4 - the same
# version the venv already has - so scipy 1.13.1 is ABI-matched to it. It is
# reached through EBPYTHONPREFIXES, so it works inside the venv.
#
# NOTE: the other run_*.sh in this repo activate /home/arghasre/scratch/BGD_venv,
# but that venv is built on python 3.10 and its site-packages has neither torch
# nor scikit-learn. /scratch/arghasre/venv is python 3.11.5 with torch 2.12.1,
# scikit-learn 1.8.0, numpy, pandas and joblib - and 3.11.5 / sklearn 1.8.0 is
# exactly what results/auc/config.json recorded. Change this line if that is
# not the environment you meant.
source /scratch/arghasre/venv/bin/activate

cd /scratch/arghasre/olson
mkdir -p logs results/contrastive

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -m contrastive.run_smoke \
    --out results/contrastive/smoke \
    --folds-from results/auc/config.json \
    --partition main --fold 0 --seed 0
