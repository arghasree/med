#!/bin/bash
#SBATCH --job-name=finnbrain_mlp14
#SBATCH --account=aip-guzdial
#SBATCH --gres=gpu:l40s.4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=5:00:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_mlp14_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_mlp14_%j.err

# Week-14 MLP depth sweep (depths 1,2,3,4,6; widths 8,16,32,64) + ridge/median baselines.
# Runs on a 1/4 L40S slice (soft-MIG, ~12 GB) -- plenty for ~2,400 rows x ~110 inputs.
# Note: networks this small may not run faster than on CPU; --device cpu still works.
# Submit:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_mlp_week14.sh

set -euo pipefail
# BGD_venv is Python 3.10.13 -> load exactly that Python, and no scipy-stack
# (scipy/matplotlib live inside the venv).  Set it up once with setup_bgd_venv.sh.
module load StdEnv/2023 python/3.10.13
source /scratch/arghasre/BGD_venv/bin/activate
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results_mlp/week14

python -c "import torch, sklearn, xgboost, openpyxl, matplotlib" || {
    echo "BGD_venv is missing packages: run setup_bgd_venv.sh first" >&2; exit 1; }
python -c "import torch, sklearn; \
print('python', __import__('sys').version.split()[0], '| torch', torch.__version__, \
      '| sklearn', sklearn.__version__, '| cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # deterministic cuBLAS

python finnbrain_mlp_week14.py \
    --data-dir ../data/FinnBrain_data \
    --out results_mlp/week14 \
    --depths 1 2 3 4 6 --widths 8 16 32 64 \
    --dropout 0.2 --weight-decay 1e-3 --lr 1e-3 \
    --max-missing 0.6 --indicator-min 0.05 \
    --cv-repeats 3 --final-seeds 3 --n-boot 2000 \
    --seed 0 --n-jobs "${SLURM_CPUS_PER_TASK}" --device cuda
