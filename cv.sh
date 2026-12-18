#!/bin/bash
#SBATCH --job-name=cv_mlp
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
# FILL IN after: sacctmgr show assoc user=$USER format=Account,DefaultAccount,QOS -p
##SBATCH --account=<acct>
#
# No GPU on purpose. 135 rows, 23 features, batch 16 -- a GPU spends its time on
# kernel-launch latency. CPU is faster here and does not tie up an L40S.

set -euo pipefail

module --force purge
# VERIFY first: module spider python
module load StdEnv/2023 python/3.11 scipy-stack
source "$SCRATCH/venvs/cv/bin/activate"

export XDG_CACHE_HOME="$SCRATCH/cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

cd "$SCRATCH/olson"
mkdir -p logs results

python cv_mlp.py \
    --out "$SCRATCH/olson/results/cv" \
    --seeds 0 1 2 3 4 \
    --n-folds 5 \
    --widths 8 16 64 128 512 \
    --layers 1 2 4 \
    --device cpu \
    --tag all

python aggregate.py --dir "$SCRATCH/olson/results/cv" --metric mae
python plots.py     --dir "$SCRATCH/olson/results/cv" --metric mae
