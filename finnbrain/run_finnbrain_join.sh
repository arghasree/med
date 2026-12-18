#!/bin/bash
#SBATCH --job-name=finnbrain_join
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_join_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_join_%j.err

# Join the four FinnBrain files into one allow-listed wide table.
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_join.sh

set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs data_joined
source /scratch/arghasre/finnbrain_venv/bin/activate

python finnbrain_join.py --data-dir ../data/FinnBrain_data --out data_joined --seed 0
