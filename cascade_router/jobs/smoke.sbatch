#!/bin/bash
# Smoke tests T1-T11 on the GPU. Submit from /scratch/arghasre/olson:  sbatch cascade_router/jobs/smoke.sbatch
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=cascade-smoke
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/logs/%x-%j.out
set -euo pipefail

module load StdEnv/2023 python/3.11 scipy-stack/2025a && source /home/arghasre/scratch/BGD_venv/bin/activate

export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"
export XDG_CACHE_HOME="$SCRATCH/.cache"

cd "$SCRATCH/olson"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok); sys.exit(0 if ok else 1)"
python -m cascade_router.smoke_tests --device cuda
# optional CPU pass for comparison:
# python -m cascade_router.smoke_tests --device cpu
