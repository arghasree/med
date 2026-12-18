#!/bin/bash
#SBATCH --account=aip-guzdial
#SBATCH --job-name=ptb_sweep
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/sweep-%j.out
#SBATCH --error=/scratch/arghasre/olson/sweep-%j.err

# 3 architectures x 3 seeds on one fixed split, keep each architecture's best
# run on the validation fold, then compare the winners against a recomputed
# baseline. Everything lands under $PROJ/sweep.
#
#   sbatch run_sweep.sh
#
# Nine 100-epoch runs on 87 rows are a matter of seconds each; the half hour is
# slack for queueing and the comparison, not a real estimate.

set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2025a

PROJ=/scratch/arghasre/olson
cd "$PROJ"

python sweep.py \
    --archs 16x1 64x1 128x1 \
    --seeds 0 1 2 \
    --split-seed 2 \
    --epochs 100 \
    --outdir "/scratch/arghasre/olson/sweep"

# To ask how much of the answer is the split rather than the initialisation,
# repeat the whole pipeline on other splits and compare the summaries:
#
#   for s in 0 1 2; do
#       python sweep.py --split-seed "$s" --outdir "$PROJ/sweep_split$s"
#   done
#
# Do not put checkpoints from different split seeds into one comparison --
# compare_models.py will refuse them, because they sit on different test rows.
