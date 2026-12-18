#!/bin/bash
#SBATCH --job-name=finnbrain_cascade14_ga32
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s.4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_cascade14_ga32_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_cascade14_ga32_%j.err

# Week 14, GA >= 32 only (preterm = 32-<37 wk): cascade_router (base model + 2 WTA heads + learned router) on top of the
# best MLP from the depth sweep (results_mlp/week14: mlp_d6_w8 = 6 hidden layers x 8
# units -> --base_arch mlp_8x6).
#   1. make_cascade_splits_week14.py -> cascade_data/week14_ga32plus_splits.npz
#      (same rows / lock-box test / missing-data handling as the MLP sweep)
#   2. python -m cascade_router.run on those splits
# Extra cascade flags are passed through, e.g. a quick first run:
#   sbatch run_cascade_week14_ga32.sh --seeds 0 --modes exact --run_name week14_smoke
# Full run:
#   sbatch /scratch/arghasre/olson/finnbrain/run_cascade_week14_ga32.sh

set -euo pipefail
# BGD_venv is Python 3.10.13: load exactly that Python, no scipy-stack.
module load StdEnv/2023 python/3.10.13
source /scratch/arghasre/BGD_venv/bin/activate
export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"
export XDG_CACHE_HOME="$SCRATCH/.cache"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

FB=/scratch/arghasre/olson/finnbrain
SPLITS=$FB/cascade_data/week14_ga32plus_splits.npz
mkdir -p "$FB/logs" "$FB/results_cascade"

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, sys; ok = torch.cuda.is_available(); \
print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', ok); sys.exit(0 if ok else 1)"

# 1. splits (cheap; rebuilt every run so they always match the current code)
cd "$FB"
python make_cascade_splits_week14.py --data-dir ../data/FinnBrain_data --min-ga 32 --out "$SPLITS"

# 2. cascade; run from the folder that contains the cascade_router package
cd /scratch/arghasre/olson
python -m cascade_router.run --device cuda \
    --data "$SPLITS" \
    --run_name week14_ga32plus_mlp8x6 \
    --out_root "$FB/results_cascade/runs" \
    --plot_root "$FB/results_cascade/plots" \
    --base_arch mlp_8x6 --base_lr 1e-3 --base_wd 1e-3 --base_bs 128 \
    --tau 259 \
    "$@"
