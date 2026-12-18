#!/bin/bash
# Actor-critic depth x width sweep: one array task per (depth, width) -> runs/<run_name>_d<D>_w<W>.
# Edit DEPTHS / WIDTHS, keep --array=0-(len(DEPTHS)*len(WIDTHS)-1). Submit from /scratch/arghasre/olson:
#   sbatch cascade_router_ppo/jobs/sweep_arch.sbatch --data processed_with_val/ptb_nptb_preprocessed.npz --run_name ppo_arch
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=ppo-arch-sweep
#SBATCH --array=0-11
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%A_%a.out
set -euo pipefail

DEPTHS=(1 2 3 4)
WIDTHS=(16 64 256)
D=${DEPTHS[$((SLURM_ARRAY_TASK_ID / ${#WIDTHS[@]}))]}
W=${WIDTHS[$((SLURM_ARRAY_TASK_ID % ${#WIDTHS[@]}))]}

RUN_NAME=ppo_v1  # PPOCfg default
args=("$@")
for i in "${!args[@]}"; do
    [[ ${args[$i]} == --run_name ]] && RUN_NAME=${args[$((i + 1))]}
done

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"
export XDG_CACHE_HOME="$SCRATCH/.cache"

cd "$SCRATCH/olson"
nvidia-smi --query-gpu=name,memory.total --format=csv
# later flags win in argparse, so these override any --run_name / --ac_depth / --ac_width in "$@"
python -m cascade_router_ppo.run --device cuda "$@" --run_name "${RUN_NAME}_d${D}_w${W}" --ac_depth "$D" --ac_width "$W"
