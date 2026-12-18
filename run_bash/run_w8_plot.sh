#!/bin/bash
#SBATCH --job-name=w8_plot
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:10:00
#SBATCH --output=/scratch/arghasre/olson/logs/w8_plot_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/w8_plot_%j.err
set -euo pipefail
module --force purge
module load StdEnv/2023 python/3.11.5
source /home/arghasre/scratch/BGD_venv/bin/activate
cd /scratch/arghasre/olson
python plot_w8_cell.py --dir results/weighted \
    --cells om1.5_R1.5_s3 om1.5_R1.5_s7 om1.5_R1.5_s14 \
    --name w8_om1.5_R1.5_pred_vs_true
