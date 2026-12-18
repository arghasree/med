#!/bin/bash
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=cascade-plot
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%j.out
set -euo pipefail

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

python -m cascade_router.plots --run_dir runs/cascade_v1 --plot_dir plots/cascade_v1 --mode rloo_explore --seed 0