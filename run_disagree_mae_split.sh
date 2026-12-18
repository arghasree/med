#!/bin/bash
#SBATCH --job-name=dh_mae_split
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0:10:00
#SBATCH --output=/scratch/arghasre/olson/logs/dh_mae_split_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/dh_mae_split_%j.err

# Preterm vs term absolute-error distributions across the four disagree_heads
# settings. Reads CSVs only -- no GPU, no refits.
#
# NOT SUBMITTED. Then: sbatch run_disagree_mae_split.sh

set -euo pipefail
cd /scratch/arghasre/olson
mkdir -p logs

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

python plot_disagree_mae_split.py --theme both --out results/disagree_mae_split

# Logistic router on the head scores: error split + loss breakup (frozen only)
python plot_logit_router_breakup.py --theme both --out results/disagree_mae_split
