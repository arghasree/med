#!/bin/bash
#SBATCH --job-name=finnbrain_eda14_ga32_scores
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_eda14_ga32_scores_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_eda14_ga32_scores_%j.err

# Week-14 EDA, GA >= 32, published scale scores (preterm 32-<37 + all term): missingness, Spearman, PCA.
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_eda_week14_ga32_scores.sh

set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results_eda/week14_ga32plus_scores
source /scratch/arghasre/finnbrain_venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python finnbrain_eda_week14.py --data-dir ../data/FinnBrain_data --min-ga 32 --features scores --out results_eda/week14_ga32plus_scores
