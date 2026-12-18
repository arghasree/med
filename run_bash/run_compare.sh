#!/bin/bash
#SBATCH --account=aip-guzdial
#SBATCH --job-name=ptb_compare
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/compare-%j.out
#SBATCH --error=/scratch/arghasre/olson/compare-%j.err

set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2025a

PROJ=/scratch/arghasre/olson
cd "$PROJ"

python compare_models.py \
    models_16x1 models_64x1 models_128x1 models/big_model \
    --outdir "$PROJ/comparison"
