#!/bin/bash
#SBATCH --job-name=finnbrain_logreg14_scores
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_logreg14_scores_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_logreg14_scores_%j.err

# Week-14 logistic on published scale scores preterm-vs-term classifier (GA >= 32), decision boundary in PCA space.
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_logreg_week14_scores.sh

set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results_logreg/week14_ga32plus_scores
source /scratch/arghasre/finnbrain_venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python finnbrain_logreg_week14.py --data-dir ../data/FinnBrain_data --min-ga 32 --features scores --out results_logreg/week14_ga32plus_scores
