#!/bin/bash
#SBATCH --job-name=finnbrain_eda14_ga32
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_eda14_ga32_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_eda14_ga32_%j.err

# Week-14 EDA restricted to GA >= 32 (preterm 32-<37 + all term): missingness, Spearman, PCA.
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_eda_week14_ga32.sh

set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results_eda/week14_ga32plus
source /scratch/arghasre/finnbrain_venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python finnbrain_eda_week14.py --data-dir ../data/FinnBrain_data --min-ga 32 --out results_eda/week14_ga32plus
