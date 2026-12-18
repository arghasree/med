#!/bin/bash
# Full pipeline (5 seeds x [5 folds + full] Stage A/B, gradient check, 3 router modes, plots) on one L40S.
# Only submit after smoke.sbatch passes. Submit from /scratch/arghasre/olson:
#   sbatch cascade_router/jobs/train.sbatch --data <splits.npz|table.csv> --run_name <name> [--flag value ...]
# Adjust --time once you have seen how long one seed takes.
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=cascade-train
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%j.out
set -euo pipefail

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"
export XDG_CACHE_HOME="$SCRATCH/.cache"

cd "$SCRATCH/olson"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok); sys.exit(0 if ok else 1)"
python -m cascade_router.run --device cuda "$@"
