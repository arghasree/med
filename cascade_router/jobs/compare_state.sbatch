#!/bin/bash
# State-input ablation plots (real vs zeros vs random). CPU only, reads finished runs, no training.
# Submit from /scratch/arghasre/olson:  sbatch cascade_router/jobs/compare_state.sbatch
#SBATCH --account=aip-guzdial
#SBATCH --job-name=cascade-compare-state
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%j.out
set -euo pipefail

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"

cd "$SCRATCH/olson"
python -m cascade_router.compare_state \
    --runs real=runs/real_v2 zeros=runs/ablation_real_v2_state_zeros random=runs/ablation_real_v2_state_random \
    --plot_dir plots/state_ablation_v2
