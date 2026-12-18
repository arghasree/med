#!/bin/bash
# PPO vs RLOO comparison plots. CPU only, reads finished runs, no training. Submit from /scratch/arghasre/olson:
#   sbatch cascade_router_ppo/jobs/compare_rloo.sbatch [--runs label=dir:mode ... --plot_dir DIR]
# With no arguments: rloo from runs/real_v2 vs ppo from runs/ppo_real_v2 -> plots/ppo_vs_rloo_v2
#SBATCH --account=aip-guzdial
#SBATCH --job-name=ppo-compare-rloo
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%j.out
set -euo pipefail

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"

cd "$SCRATCH/olson"
if [[ $# -eq 0 ]]; then
    set -- --runs rloo=runs/real_v2:rloo ppo=runs/ppo_real_v2:ppo --plot_dir plots/ppo_vs_rloo_v2
fi
python -m cascade_router_ppo.compare_rloo "$@"
