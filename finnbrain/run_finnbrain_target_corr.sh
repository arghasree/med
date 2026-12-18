#!/bin/bash
#SBATCH --job-name=finnbrain_target_corr
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_target_corr_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_target_corr_%j.err

# Per-variable correlation with GA + one plot per variable, weeks 14, 24, 34.
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_target_corr.sh
set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results_corr
source /scratch/arghasre/finnbrain_venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python finnbrain_target_corr.py --data-dir ../data/FinnBrain_data --weeks 14 24 34 --groups preterm term
