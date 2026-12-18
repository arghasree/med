#!/bin/bash
# Same full pipeline as train.sbatch, but the judge's state block (t / a_{t-1} embeddings) is replaced by
#   task 0: zeros          -> runs/<run_name>_state_zeros,  plots/<run_name>_state_zeros
#   task 1: N(0,1) noise   -> runs/<run_name>_state_random, plots/<run_name>_state_random
# Submit from /scratch/arghasre/olson with the same flags you used for train.sbatch:
#   sbatch cascade_router/jobs/train_state_ablation.sbatch --data <splits.npz|table.csv> --run_name <name> [--flag value ...]
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=cascade-state-ablation
#SBATCH --array=0-1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%A_%a.out
set -euo pipefail

FILLS=(zeros random)
FILL=${FILLS[$SLURM_ARRAY_TASK_ID]}

RUN_NAME=cascade_v1  # Cfg default
args=("$@")
for i in "${!args[@]}"; do
    [[ ${args[$i]} == --run_name ]] && RUN_NAME=${args[$((i + 1))]}
done

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"
export XDG_CACHE_HOME="$SCRATCH/.cache"

cd "$SCRATCH/olson"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok); sys.exit(0 if ok else 1)"
# later flags win in argparse, so these override any --run_name / --router_state_fill in "$@"
python -m cascade_router.run --device cuda "$@" --run_name "${RUN_NAME}_state_${FILL}" --router_state_fill "$FILL"


# sbatch cascade_router/jobs/train.sbatch --data processed_with_val/ptb_nptb_preprocessed.npz --run_name real_v2
# sbatch cascade_router/jobs/train_state_ablation.sbatch --data processed_with_val/ptb_nptb_preprocessed.npz --run_name ablation_real_v2