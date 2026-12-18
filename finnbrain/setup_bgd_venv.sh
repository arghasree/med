#!/bin/bash
#SBATCH --job-name=setup_bgd_venv
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/setup_bgd_venv_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/setup_bgd_venv_%j.err

# Add the FinnBrain dependencies to BGD_venv (Python 3.10.13) from the Alliance
# wheelhouse (--no-index: cluster-built wheels, no internet needed).
# BGD_venv was built with python/3.10.13, so ONLY that Python module is loaded --
# loading python/3.11 or scipy-stack on top would mix incompatible packages.
# Everything (scipy, matplotlib, ...) is installed inside the venv instead.
#
# Run either way (not on the login node):
#   sbatch /scratch/arghasre/olson/finnbrain/setup_bgd_venv.sh
#   or inside an salloc session:  bash /scratch/arghasre/olson/finnbrain/setup_bgd_venv.sh

set -euo pipefail
module load StdEnv/2023 python/3.10.13
source /scratch/arghasre/BGD_venv/bin/activate

python --version
pip install --no-index --upgrade pip
pip install --no-index \
    numpy pandas scipy scikit-learn xgboost openpyxl \
    matplotlib seaborn tqdm torch

python - <<'EOF'
import sys, numpy, pandas, scipy, sklearn, xgboost, openpyxl, matplotlib, seaborn, tqdm, torch
print("python", sys.version.split()[0])
for m in (numpy, pandas, scipy, sklearn, xgboost, openpyxl, matplotlib, seaborn, tqdm, torch):
    print(f"  {m.__name__:12s} {m.__version__}")
print("  torch CUDA build:", torch.version.cuda, "| GPU visible here:", torch.cuda.is_available())
EOF
echo "BGD_venv ready"
