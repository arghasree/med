#!/bin/bash
#SBATCH --job-name=finnbrain_mlpclf14
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_mlpclf14_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_mlpclf14_%j.err

# Week-14 preterm-vs-term MLP classifier (cascade base arch mlp_8x6, GA >= 32),
# decision boundary in PCA space.  CPU only (tiny network).
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_mlpclf_week14.sh [extra flags]

set -euo pipefail
module load StdEnv/2023 python/3.10.13
source /scratch/arghasre/BGD_venv/bin/activate
export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results_mlpclf/week14_ga32plus
python finnbrain_mlpclf_week14.py --data-dir ../data/FinnBrain_data --min-ga 32 \
    --out results_mlpclf/week14_ga32plus "$@"
