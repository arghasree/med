#!/bin/bash
#SBATCH --account=aip-guzdial
#SBATCH --job-name=ptb_128x1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/train-128x1-%j.out
#SBATCH --error=/scratch/arghasre/olson/train-128x1-%j.err

set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2025a

PROJ=/scratch/arghasre/olson
cd "$PROJ"

python train.py --hidden 8 --layers 1 \
    --outdir "/scratch/arghasre/olson/models_8x1" \
    --figdir "/scratch/arghasre/olson/figures_8x1"
