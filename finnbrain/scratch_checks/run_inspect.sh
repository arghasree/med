#!/bin/bash
#SBATCH --job-name=fb_inspect14
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:10:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/fb_inspect14_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/fb_inspect14_%j.err
set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
source /scratch/arghasre/finnbrain_venv/bin/activate
python /scratch/arghasre/olson/finnbrain/scratch_checks/inspect_items14.py
