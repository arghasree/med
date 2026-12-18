#!/bin/bash
#SBATCH --job-name=finnbrain_xgb
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_xgb_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_xgb_%j.err

# FinnBrain gestational-age model: three landmark models (week 14 / 24 / 34),
# each 20 hyper-parameter settings x 15 CV fits, then one test evaluation.
# CPU only; expected well under an hour on 8 cores.
# Preprocessing is described in notes/preprocessing.md.
# Submit from anywhere:  sbatch /scratch/arghasre/olson/finnbrain/run_finnbrain_xgb.sh

set -euo pipefail
module load StdEnv/2023 python/3.11.5 scipy-stack/2025a
cd /scratch/arghasre/olson/finnbrain
mkdir -p logs results

# BGD_venv (Python 3.10) has no xgboost / scikit-learn / openpyxl, so use a
# dedicated Python 3.11 venv.  Built on the first run from the Alliance
# wheelhouse (no internet needed); later runs reuse it.  numpy, pandas, scipy
# and matplotlib come from the scipy-stack module.
VENV=/scratch/arghasre/finnbrain_venv
if [ ! -f "$VENV/bin/activate" ]; then
    virtualenv --no-download "$VENV"
fi
source "$VENV/bin/activate"
python -c "import xgboost, sklearn, openpyxl" 2>/dev/null || \
    pip install --no-index xgboost scikit-learn openpyxl
python -c "import xgboost, sklearn, openpyxl, pandas, matplotlib; \
print('xgboost', xgboost.__version__, '| sklearn', sklearn.__version__)"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python finnbrain_xgb.py \
    --data-dir ../data/FinnBrain_data \
    --out results \
    --landmarks 14 24 34 \
    --n-configs 20 --cv-repeats 3 --n-boot 2000 \
    --seed 0 --n-jobs "${SLURM_CPUS_PER_TASK}"
